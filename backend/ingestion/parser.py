from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import pandas as pd
import pypdf
from docx import Document

# pypdf warns about unimplemented font encodings (e.g. SymbolSetEncoding) — harmless
logging.getLogger("pypdf").setLevel(logging.ERROR)


@dataclass
class Chunk:
    text: str
    source: str       # filename
    page: int         # 0-indexed; -1 for table chunks
    chunk_type: str   # "prose" | "table"
    chunk_id: int = 0


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".csv", ".xlsx", ".xls", ".txt", ".md", ".pptx"}


def _chunks_from_text(
    text: str,
    source: str,
    page: int,
    chunk_type: str,
    chunk_size: int = 400,
    overlap: int = 80,
) -> List[Chunk]:
    """Split text at sentence boundaries with sentence-level overlap.

    Falls back to word-window splitting for text without sentence punctuation.
    """
    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s.strip()]

    if len(sents) < 2:
        # No sentence boundaries — fall back to word-window chunking
        words = text.split()
        step = max(1, chunk_size - overlap)
        return [
            Chunk(text=" ".join(words[i : i + chunk_size]).strip(), source=source, page=page, chunk_type=chunk_type)
            for i in range(0, max(1, len(words)), step)
            if " ".join(words[i : i + chunk_size]).strip()
        ]

    # Carry ~overlap/40 sentences forward (avg sentence ≈ 40 words)
    overlap_sents = max(1, overlap // 40)
    chunks: List[Chunk] = []
    current: List[str] = []
    current_words = 0

    for sent in sents:
        sent_words = len(sent.split())
        if current_words + sent_words > chunk_size and current:
            chunks.append(Chunk(text=" ".join(current), source=source, page=page, chunk_type=chunk_type))
            current = current[-overlap_sents:]
            current_words = sum(len(s.split()) for s in current)
        current.append(sent)
        current_words += sent_words

    if current:
        chunks.append(Chunk(text=" ".join(current), source=source, page=page, chunk_type=chunk_type))

    return chunks


def ingest_pdf(path: Path, chunk_size: int = 400, overlap: int = 80) -> List[Chunk]:
    chunks: List[Chunk] = []
    reader = pypdf.PdfReader(str(path))
    for page_num, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            continue
        if text.strip():
            chunks.extend(_chunks_from_text(text, path.name, page_num, "prose", chunk_size, overlap))
    return chunks


def ingest_docx(path: Path, chunk_size: int = 400, overlap: int = 80) -> List[Chunk]:
    doc = Document(str(path))
    chunks: List[Chunk] = []

    prose_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    if prose_text.strip():
        chunks.extend(_chunks_from_text(prose_text, path.name, 0, "prose", chunk_size, overlap))

    for table in doc.tables:
        headers = [cell.text.strip() for cell in table.rows[0].cells] if table.rows else []
        for row in table.rows[1:]:
            cells = [cell.text.strip() for cell in row.cells]
            row_text = " | ".join(f"{h}: {c}" for h, c in zip(headers, cells) if c)
            if row_text.strip():
                chunks.append(Chunk(text=row_text, source=path.name, page=-1, chunk_type="table"))
    return chunks


def ingest_tabular(path: Path) -> List[Chunk]:
    """CSV / Excel — each row becomes one table chunk."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(str(path))
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(str(path))
    else:
        return []

    headers = df.columns.tolist()
    chunks: List[Chunk] = []
    for _, row in df.iterrows():
        row_text = " | ".join(f"{col}: {val}" for col, val in zip(headers, row) if str(val).strip())
        if row_text.strip():
            chunks.append(Chunk(text=row_text, source=path.name, page=-1, chunk_type="table"))
    return chunks


def ingest_text(path: Path, chunk_size: int = 400, overlap: int = 80) -> List[Chunk]:
    """Plain text (.txt) and Markdown (.md) files."""
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []
    # Strip markdown syntax characters for cleaner text
    if path.suffix.lower() == ".md":
        raw = re.sub(r"#{1,6}\s", "", raw)        # headings
        raw = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", raw)  # bold/italic
        raw = re.sub(r"`{1,3}[^`]*`{1,3}", "", raw)         # code
        raw = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw)  # links
    if raw.strip():
        return _chunks_from_text(raw, path.name, 0, "prose", chunk_size, overlap)
    return []


def ingest_pptx(path: Path, chunk_size: int = 400, overlap: int = 80) -> List[Chunk]:
    """PowerPoint files — each slide becomes a prose chunk."""
    try:
        from pptx import Presentation  # lazy import to avoid hard dependency at module level
    except ImportError:
        raise ImportError("python-pptx is required for .pptx support: pip install python-pptx")

    prs = Presentation(str(path))
    chunks: List[Chunk] = []
    for slide_num, slide in enumerate(prs.slides):
        texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                texts.append(shape.text.strip())
        slide_text = "\n".join(texts)
        if slide_text:
            chunks.extend(_chunks_from_text(slide_text, path.name, slide_num, "prose", chunk_size, overlap))
    return chunks


def ingest_file(path: Path, chunk_size: int = 400, overlap: int = 80) -> List[Chunk]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return ingest_pdf(path, chunk_size, overlap)
    elif suffix == ".docx":
        return ingest_docx(path, chunk_size, overlap)
    elif suffix in (".csv", ".xlsx", ".xls"):
        return ingest_tabular(path)
    elif suffix in (".txt", ".md"):
        return ingest_text(path, chunk_size, overlap)
    elif suffix == ".pptx":
        return ingest_pptx(path, chunk_size, overlap)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def ingest_directory(directory: Path, chunk_size: int = 400, overlap: int = 80) -> List[Chunk]:
    all_chunks: List[Chunk] = []
    for file_path in sorted(directory.iterdir()):
        if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                all_chunks.extend(ingest_file(file_path, chunk_size, overlap))
            except Exception as e:
                print(f"[ingest] Skipping {file_path.name}: {e}")

    for idx, chunk in enumerate(all_chunks):
        chunk.chunk_id = idx

    return all_chunks
