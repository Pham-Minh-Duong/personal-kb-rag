"""Hybrid retrieval engine combining Dense Vector Search + BM25 + RRF Fusion.

Includes Vietnamese diacritic-folding token expansion so exact keyword queries
match even when accents are omitted or phrased differently.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any

from src.schemas import Citation, RetrievalMode

WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def strip_accents(text: str) -> str:
    """Fold Unicode accents (handles Vietnamese đ/Đ explicitly)."""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def tokenize(text: str, include_folded: bool = True) -> list[str]:
    """Tokenize multilingual/Vietnamese text into lowercased word tokens."""
    lower = text.lower()
    tokens = WORD_RE.findall(lower)
    if not include_folded:
        return tokens
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(tok)
        folded = strip_accents(tok)
        if folded != tok:
            expanded.append(folded)
    return expanded


@dataclass
class IndexedChunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, Any]


class BM25Index:
    """Okapi BM25 index with BM25+ IDF smoothing so terms remain informative on small KBs."""

    def __init__(self, chunks: list[IndexedChunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._tokenized = [tokenize(c.text) for c in chunks]
        self._doc_lens = [len(t) for t in self._tokenized]
        self._avgdl = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 0.0
        self._term_freqs = [Counter(t) for t in self._tokenized]

        self._df: dict[str, int] = {}
        for tf in self._tokenized:
            for term in set(tf):
                self._df[term] = self._df.get(term, 0) + 1

    def score_all(self, query: str) -> list[float]:
        n_docs = len(self.chunks)
        if n_docs == 0:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return [0.0] * n_docs

        # Positive-IDF Okapi BM25 variant (log((N - df + 0.5)/(df + 0.5) + 1.0))
        # prevents terms appearing in >=50% of a small personal KB from collapsing to 0.
        scores = [0.0] * n_docs
        avgdl = self._avgdl or 1.0
        for q_term in q_tokens:
            df = self._df.get(q_term, 0)
            if df == 0:
                continue
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for i, tf in enumerate(self._term_freqs):
                freq = tf.get(q_term, 0)
                if freq == 0:
                    continue
                denom = freq + self.k1 * (1.0 - self.b + self.b * (self._doc_lens[i] / avgdl))
                scores[i] += idf * (freq * (self.k1 + 1.0)) / denom
        return scores


def make_snippet(text: str, max_chars: int = 320) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def reciprocal_rank_fusion(
    dense_ranked: list[tuple[IndexedChunk, float]],
    bm25_ranked: list[tuple[IndexedChunk, float]],
    top_k: int = 4,
    rrf_k: int = 60,
    mode: RetrievalMode = "hybrid",
) -> list[Citation]:
    """Fuse dense and sparse rankings using Reciprocal Rank Fusion (RRF).

    In ``dense`` mode, results are ordered by cosine similarity.
    In ``bm25`` mode, results are ordered by BM25 score (dropping zero-score items).
    In ``hybrid`` mode, results are fused via ``sum(1 / (rrf_k + rank))``.
    """
    dense_score_map: dict[str, float] = {c.chunk_id: s for c, s in dense_ranked}
    bm25_score_map: dict[str, float] = {c.chunk_id: s for c, s in bm25_ranked}
    chunk_map: dict[str, IndexedChunk] = {}
    for c, _ in dense_ranked:
        chunk_map[c.chunk_id] = c
    for c, _ in bm25_ranked:
        chunk_map[c.chunk_id] = c

    if mode == "dense":
        ordered = [(c.chunk_id, score, None) for c, score in dense_ranked[:top_k]]
    elif mode == "bm25":
        nonzero = [(c, score) for c, score in bm25_ranked if score > 0.0]
        ordered = [(c.chunk_id, score, None) for c, score in nonzero[:top_k]]
    else:
        rrf_scores: dict[str, float] = {}
        for rank, (chunk, _) in enumerate(dense_ranked, start=1):
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (
                rrf_k + rank
            )
        for rank, (chunk, score) in enumerate(bm25_ranked, start=1):
            if score <= 0.0:
                continue
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (
                rrf_k + rank
            )
        sorted_ids = sorted(
            rrf_scores.items(),
            key=lambda item: (item[1], dense_score_map.get(item[0], 0.0)),
            reverse=True,
        )[:top_k]
        ordered = [(cid, rrf_val, rrf_val) for cid, rrf_val in sorted_ids]

    citations: list[Citation] = []
    for idx, (cid, primary_score, rrf_val) in enumerate(ordered, start=1):
        chunk = chunk_map[cid]
        meta = chunk.metadata
        dense_val = dense_score_map.get(cid)
        bm25_val = bm25_score_map.get(cid)
        citations.append(
            Citation(
                index=idx,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                source=str(meta.get("source", "unknown")),
                page=meta.get("page"),
                chunk_index=int(meta.get("chunk_index", 0)),
                snippet=make_snippet(chunk.text),
                score=round(float(primary_score), 6),
                dense_score=round(float(dense_val), 4) if dense_val is not None else None,
                bm25_score=round(float(bm25_val), 4) if bm25_val is not None else None,
                rrf_score=round(float(rrf_val), 6) if rrf_val is not None else None,
            )
        )
    return citations
