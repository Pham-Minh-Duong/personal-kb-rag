"""Grounded RAG orchestration with inline citations, refusal gate, and Ollama streaming."""

from __future__ import annotations

import json
import time
from collections.abc import Generator
from typing import Any

import httpx

from src.config import Settings
from src.schemas import ChatResponse, Citation, RetrievalMode
from src.vector_db import KnowledgeBaseStore

REFUSAL_MESSAGE = (
    "Mình chưa tìm thấy thông tin đủ liên quan trong kho tài liệu hiện tại để trả lời câu hỏi này "
    "một cách chắc chắn. Bạn hãy thử tải thêm tài liệu phù hợp hoặc diễn đạt lại câu hỏi."
)

SYSTEM_PROMPT = (
    "Bạn là trợ lý tra cứu tri thức cá nhân chính xác và trung thực. "
    "CHỈ được trả lời dựa trên các đoạn ngữ cảnh được đánh số [1], [2], ... bên dưới. "
    "Khi nêu thông tin từ nguồn nào, hãy gắn trích dẫn inline dạng [1], [2]. "
    "Nếu ngữ cảnh không chứa đủ thông tin để trả lời, hãy nói rõ rằng không tìm thấy trong tài liệu "
    "và tuyệt đối không tự bịa thêm thông tin."
)


def build_prompt(question: str, citations: list[Citation], chunk_texts: dict[str, str]) -> str:
    context_blocks: list[str] = []
    for c in citations:
        page_info = f", trang {c.page}" if c.page is not None else ""
        full_text = chunk_texts.get(c.chunk_id, c.snippet)
        context_blocks.append(f"[{c.index}] (Nguồn: {c.source}{page_info})\n{full_text}")

    joined_context = "\n\n---\n\n".join(context_blocks)
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Ngữ cảnh:\n{joined_context}\n\n"
        f"Câu hỏi: {question}\n\n"
        f"Trả lời ngắn gọn, rõ ràng bằng tiếng Việt (kèm trích dẫn [1], [2]...):"
    )


class RAGEngine:
    """Coordinates hybrid retrieval, confidence gating, and local Ollama generation."""

    def __init__(self, store: KnowledgeBaseStore, settings: Settings):
        self.store = store
        self.settings = settings

    def check_ollama(self) -> bool:
        try:
            with httpx.Client(timeout=3.0) as client:
                r = client.get(f"{self.settings.ollama_base_url}/api/tags")
                return r.status_code == 200
        except Exception:
            return False

    def list_ollama_models(self) -> list[str]:
        try:
            with httpx.Client(timeout=3.0) as client:
                r = client.get(f"{self.settings.ollama_base_url}/api/tags")
                if r.status_code != 200:
                    return [self.settings.ollama_model]
                models = [
                    str(m.get("name", ""))
                    for m in r.json().get("models", [])
                    if m.get("name") and "embed" not in str(m.get("name", "")).lower()
                ]
                return models or [self.settings.ollama_model]
        except Exception:
            return [self.settings.ollama_model]

    def _is_grounded(
        self,
        citations: list[Citation],
        mode: RetrievalMode,
        min_relevance: float,
    ) -> bool:
        if not citations:
            return False
        if mode == "bm25":
            return any((c.bm25_score or 0.0) > 0.0 for c in citations)
        # In dense or hybrid mode, require cosine similarity to meet the refusal threshold
        # (prevents common Vietnamese syllables from bypassing the gate via low BM25 hits).
        best_dense = max((c.dense_score or 0.0) for c in citations)
        return best_dense >= min_relevance

    def _generate_ollama(self, prompt: str, model: str) -> str:
        with httpx.Client(timeout=self.settings.ollama_timeout) as client:
            resp = client.post(
                f"{self.settings.ollama_base_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.1},
                },
            )
            resp.raise_for_status()
            return str(resp.json().get("response", "")).strip()

    def _stream_ollama(self, prompt: str, model: str) -> Generator[str, None, None]:
        with httpx.Client(timeout=self.settings.ollama_timeout) as client:
            with client.stream(
                "POST",
                f"{self.settings.ollama_base_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": True,
                    "options": {"temperature": 0.1},
                },
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    payload = json.loads(line)
                    token = payload.get("response", "")
                    if token:
                        yield token
                    if payload.get("done"):
                        break

    def answer(
        self,
        question: str,
        model: str | None = None,
        top_k: int | None = None,
        mode: RetrievalMode = "hybrid",
        source_filter: str | None = None,
        min_relevance: float | None = None,
    ) -> ChatResponse:
        t_start = time.perf_counter()
        chosen_model = model or self.settings.ollama_model
        threshold = (
            self.settings.min_relevance_score if min_relevance is None else min_relevance
        )

        citations, retrieval_ms = self.store.search(
            query=question,
            top_k=top_k or self.settings.default_top_k,
            mode=mode,
            source_filter=source_filter,
        )

        if not self._is_grounded(citations, mode=mode, min_relevance=threshold):
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            return ChatResponse(
                question=question,
                answer=REFUSAL_MESSAGE,
                model=chosen_model,
                mode=mode,
                grounded=False,
                citations=citations,
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                total_ms=total_ms,
            )

        chunk_texts = self.store.get_chunk_texts([c.chunk_id for c in citations])
        prompt = build_prompt(question, citations, chunk_texts)

        t_gen = time.perf_counter()
        text = self._generate_ollama(prompt, model=chosen_model)
        generation_ms = round((time.perf_counter() - t_gen) * 1000, 2)
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)

        return ChatResponse(
            question=question,
            answer=text,
            model=chosen_model,
            mode=mode,
            grounded=True,
            citations=citations,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
        )

    def stream_events(
        self,
        question: str,
        model: str | None = None,
        top_k: int | None = None,
        mode: RetrievalMode = "hybrid",
        source_filter: str | None = None,
        min_relevance: float | None = None,
    ) -> Generator[str, None, None]:
        """Yield Server-Sent Events (SSE): metadata/citations -> tokens -> done."""
        def _sse(event: str, data: dict[str, Any]) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        t_start = time.perf_counter()
        chosen_model = model or self.settings.ollama_model
        threshold = (
            self.settings.min_relevance_score if min_relevance is None else min_relevance
        )

        citations, retrieval_ms = self.store.search(
            query=question,
            top_k=top_k or self.settings.default_top_k,
            mode=mode,
            source_filter=source_filter,
        )
        grounded = self._is_grounded(citations, mode=mode, min_relevance=threshold)

        yield _sse(
            "citations",
            {
                "grounded": grounded,
                "mode": mode,
                "model": chosen_model,
                "retrieval_ms": retrieval_ms,
                "citations": [c.model_dump() for c in citations],
            },
        )

        if not grounded:
            yield _sse("token", {"text": REFUSAL_MESSAGE})
            yield _sse(
                "done",
                {"generation_ms": 0.0, "total_ms": round((time.perf_counter() - t_start) * 1000, 2)},
            )
            return

        chunk_texts = self.store.get_chunk_texts([c.chunk_id for c in citations])
        prompt = build_prompt(question, citations, chunk_texts)
        t_gen = time.perf_counter()
        try:
            for token in self._stream_ollama(prompt, model=chosen_model):
                yield _sse("token", {"text": token})
        except Exception as exc:
            yield _sse("error", {"detail": str(exc)})
            return

        generation_ms = round((time.perf_counter() - t_gen) * 1000, 2)
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        yield _sse("done", {"generation_ms": generation_ms, "total_ms": total_ms})
