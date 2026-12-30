"""Pluggable, cached embedding providers for local-first RAG.

Supported providers:
- ``sentence_transformers``: multilingual HuggingFace embeddings (default)
- ``ollama``: local Ollama embedding API (e.g. ``nomic-embed-text``)
- ``hash``: fast deterministic bag-of-ngrams embedding (unit tests / offline CI)
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx

TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


class EmbeddingProvider(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


class SentenceTransformerEmbedder:
    """Lazy-loading cached SentenceTransformer embedder."""

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class OllamaEmbedder:
    """Local Ollama embedding client using ``/api/embed`` (with ``/api/embeddings`` fallback)."""

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        timeout: float = 60.0,
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model_name, "input": texts},
            )
            if resp.status_code == 200:
                payload = resp.json()
                embeddings = payload.get("embeddings")
                if embeddings and len(embeddings) == len(texts):
                    return [_l2_normalize(list(map(float, vec))) for vec in embeddings]

            # Fallback for older Ollama versions
            results: list[list[float]] = []
            for text in texts:
                r = client.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model_name, "prompt": text},
                )
                r.raise_for_status()
                results.append(_l2_normalize(list(map(float, r.json()["embedding"]))))
            return results

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HashingEmbedder:
    """Deterministic zero-dependency embedder for fast offline tests."""

    def __init__(self, dim: int = 256, model_name: str = "deterministic-hash-256"):
        self.dim = dim
        self.model_name = model_name

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = [t.lower() for t in TOKEN_RE.findall(text)]
        features = list(tokens)
        # Add character trigrams for Vietnamese/diacritic robustness
        lower = text.lower()
        for i in range(max(len(lower) - 2, 0)):
            tri = lower[i : i + 3].strip()
            if len(tri) >= 2:
                features.append(f"#{tri}")
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        return _l2_normalize(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode_one(text)


def create_embedder(
    provider: str,
    model_name: str,
    ollama_base_url: str = "http://localhost:11434",
    timeout: float = 60.0,
) -> EmbeddingProvider:
    normalized = provider.strip().lower()
    if normalized == "ollama":
        return OllamaEmbedder(
            model_name=model_name, base_url=ollama_base_url, timeout=timeout
        )
    if normalized == "hash":
        return HashingEmbedder(model_name=model_name or "deterministic-hash-256")
    if normalized in ("sentence_transformers", "sentence-transformers", "hf"):
        return SentenceTransformerEmbedder(model_name=model_name)
    raise ValueError(f"Unsupported embedding provider: '{provider}'")
