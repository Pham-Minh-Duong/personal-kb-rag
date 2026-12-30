"""Unit tests for multi-format loading, chunking overlap, and SHA-256 deduplication."""

from pathlib import Path

import pytest
from docx import Document

from src.document_loader import load_directory, load_file, split_text_with_overlap


def test_split_text_with_overlap_preserves_content():
    text = (
        "Đoạn một giải thích cách FastAPI xử lý REST API nhanh và gọn. "
        "Đoạn hai nói về ChromaDB lưu trữ vector đa ngôn ngữ cục bộ. "
        "Đoạn ba mô tả thuật toán Reciprocal Rank Fusion kết hợp BM25 và dense search."
    )
    chunks = split_text_with_overlap(text, chunk_size=90, chunk_overlap=20)
    assert len(chunks) >= 2
    assert all(len(c) <= 95 for c in chunks)
    assert "FastAPI" in chunks[0]
    assert any("Reciprocal Rank Fusion" in c for c in chunks)
    assert "dense search" in chunks[-1]
    assert not chunks[-1].startswith("t hợp")


def test_split_text_invalid_params():
    with pytest.raises(ValueError):
        split_text_with_overlap("hello", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        split_text_with_overlap("hello", chunk_size=50, chunk_overlap=50)


def test_load_docx_includes_tables(tmp_path: Path):
    file_path = tmp_path / "sample.docx"
    doc = Document()
    doc.add_paragraph("Kiến trúc RAG cục bộ với Ollama.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Thành phần"
    table.cell(0, 1).text = "Công nghệ"
    table.cell(1, 0).text = "Vector DB"
    table.cell(1, 1).text = "ChromaDB"
    doc.save(str(file_path))

    parsed = load_file(file_path, chunk_size=300, chunk_overlap=30)
    assert parsed.file_type == "docx"
    assert len(parsed.chunks) == 1
    assert "Ollama" in parsed.chunks[0].text
    assert "Vector DB | ChromaDB" in parsed.chunks[0].text


def test_load_md_and_deterministic_hash(tmp_path: Path):
    p1 = tmp_path / "a.md"
    p2 = tmp_path / "b.md"
    content = "# RAG Notes\n\nHybrid search improves recall on exact error codes."
    p1.write_text(content, encoding="utf-8")
    p2.write_text(content, encoding="utf-8")

    d1 = load_file(p1)
    d2 = load_file(p2)
    assert d1.sha256 == d2.sha256
    assert d1.doc_id == d2.doc_id


def test_load_unsupported_extension_raises(tmp_path: Path):
    bad = tmp_path / "archive.zip"
    bad.write_bytes(b"PK")
    with pytest.raises(ValueError):
        load_file(bad)


def test_load_directory_skips_temp_and_hidden(tmp_path: Path):
    (tmp_path / "note.txt").write_text("ChromaDB local vector database.", encoding="utf-8")
    (tmp_path / "~$temp.docx").write_text("ignore", encoding="utf-8")
    (tmp_path / ".hidden.md").write_text("ignore", encoding="utf-8")

    docs = load_directory(tmp_path)
    assert [d.source for d in docs] == ["note.txt"]
