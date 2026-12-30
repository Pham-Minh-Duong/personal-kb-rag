"""Multi-format document loader and metadata-aware chunking pipeline.

Supports: .docx (paragraphs + tables), .pdf (page-by-page), .txt, and .md.
Computes SHA-256 content hashes for deterministic doc_ids and deduplication.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_EXTENSIONS = {".docx", ".pdf", ".txt", ".md"}


@dataclass(frozen=True)
class TextSegment:
    text: str
    page: int | None = None


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ParsedDocument:
    doc_id: str
    source: str
    file_type: str
    sha256: str
    char_count: int
    chunks: list[DocumentChunk]


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_doc_id(sha256_hex: str) -> str:
    return f"doc_{sha256_hex[:16]}"


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _load_docx_segments(path: Path) -> list[TextSegment]:
    from docx import Document

    doc = Document(str(path))
    parts: list[str] = []
    for para in doc.paragraphs:
        cleaned = para.text.strip()
        if cleaned:
            parts.append(cleaned)
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            row_text = " | ".join(c for c in cells if c)
            if row_text:
                parts.append(row_text)
    merged = _normalize_text("\n".join(parts))
    return [TextSegment(text=merged, page=None)] if merged else []


def _load_pdf_segments(path: Path) -> list[TextSegment]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    segments: list[TextSegment] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = _normalize_text(page.extract_text() or "")
        if extracted:
            segments.append(TextSegment(text=extracted, page=idx))
    return segments


def _load_text_segments(path: Path) -> list[TextSegment]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1258", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="replace")
    merged = _normalize_text(text)
    return [TextSegment(text=merged, page=None)] if merged else []


def split_text_with_overlap(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[str]:
    """Deterministic recursive-style text splitter preserving paragraph/sentence breaks."""
    cleaned = _normalize_text(text)
    if not cleaned:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)
    break_tokens = ("\n\n", "\n", ". ", "; ", ", ", " ")

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Look back within the second half of the window for a clean boundary
            search_floor = start + max(chunk_size // 2, 1)
            best_break = -1
            for token in break_tokens:
                pos = cleaned.rfind(token, search_floor, end)
                if pos != -1:
                    best_break = pos + len(token)
                    break
            if best_break != -1:
                end = best_break

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        # Snap overlap start forward to the next whitespace boundary to avoid mid-word cuts
        if next_start < text_len and not cleaned[next_start - 1].isspace():
            next_space = cleaned.find(" ", next_start, end)
            if next_space != -1:
                next_start = next_space + 1
        start = next_start

    return chunks


def load_file(
    file_path: str | os.PathLike[str],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
    source_name: str | None = None,
) -> ParsedDocument:
    """Load, hash, and chunk a single supported document."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    file_bytes = path.read_bytes()
    sha256_hex = compute_sha256(file_bytes)
    doc_id = make_doc_id(sha256_hex)
    display_name = source_name or path.name

    if ext == ".docx":
        segments = _load_docx_segments(path)
    elif ext == ".pdf":
        segments = _load_pdf_segments(path)
    else:
        segments = _load_text_segments(path)

    chunks: list[DocumentChunk] = []
    chunk_idx = 0
    total_chars = 0

    for seg in segments:
        total_chars += len(seg.text)
        for piece in split_text_with_overlap(
            seg.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        ):
            metadata: dict[str, Any] = {
                "doc_id": doc_id,
                "source": display_name,
                "file_type": ext.lstrip("."),
                "chunk_index": chunk_idx,
                "sha256": sha256_hex,
                "char_count": len(piece),
            }
            if seg.page is not None:
                metadata["page"] = seg.page
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}_c{chunk_idx:04d}",
                    doc_id=doc_id,
                    text=piece,
                    metadata=metadata,
                )
            )
            chunk_idx += 1

    return ParsedDocument(
        doc_id=doc_id,
        source=display_name,
        file_type=ext.lstrip("."),
        sha256=sha256_hex,
        char_count=total_chars,
        chunks=chunks,
    )


def load_directory(
    data_dir: str | os.PathLike[str],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[ParsedDocument]:
    """Load all supported documents from a directory, skipping hidden/temp files."""
    folder = Path(data_dir)
    if not folder.exists():
        return []

    parsed: list[ParsedDocument] = []
    for entry in sorted(folder.iterdir()):
        if not entry.is_file():
            continue
        if entry.name.startswith("~$") or entry.name.startswith("."):
            continue
        if entry.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        parsed.append(load_file(entry, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return parsed
