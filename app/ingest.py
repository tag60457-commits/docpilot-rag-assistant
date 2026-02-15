from __future__ import annotations

import re
from typing import List

from pypdf import PdfReader

from .rag import Chunk


def _clean_text(t: str) -> str:
    t = t.replace("\u00a0", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def chunk_text(text: str, *, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """Simple character chunker that tries to avoid splitting words."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be < chunk_size")

    text = _clean_text(text)
    if not text:
        return []

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        # try to break on a space
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + int(chunk_size * 0.6):
                end = space
        chunks.append(text[start:end].strip())
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def ingest_pdf(path: str, *, doc_id: str) -> List[Chunk]:
    reader = PdfReader(path)
    out: List[Chunk] = []
    chunk_id = 0
    for i, page in enumerate(reader.pages):
        raw = page.extract_text() or ""
        raw = _clean_text(raw)
        if not raw:
            continue
        for piece in chunk_text(raw):
            out.append(Chunk(doc_id=doc_id, chunk_id=chunk_id, text=piece, page=i + 1))
            chunk_id += 1
    return out
