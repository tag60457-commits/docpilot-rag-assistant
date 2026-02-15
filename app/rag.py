from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    import faiss  # type: ignore
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        "FAISS import failed. Install faiss-cpu and ensure your Python/OS match."
    ) from e


@dataclass
class Chunk:
    doc_id: str
    chunk_id: int
    text: str
    page: int


class VectorIndex:
    def __init__(self, embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(embed_model)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dim)
        self.chunks: List[Chunk] = []
        self._norm = True

    def _embed(self, texts: List[str]) -> np.ndarray:
        emb = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=self._norm)
        if emb.dtype != np.float32:
            emb = emb.astype(np.float32)
        return emb

    def add(self, chunks: List[Chunk]):
        if not chunks:
            return
        emb = self._embed([c.text for c in chunks])
        self.index.add(emb)
        self.chunks.extend(chunks)

    def search(self, query: str, k: int = 5) -> List[Tuple[Chunk, float]]:
        if len(self.chunks) == 0:
            return []
        q = self._embed([query])
        scores, ids = self.index.search(q, k)
        out: List[Tuple[Chunk, float]] = []
        for idx, score in zip(ids[0].tolist(), scores[0].tolist()):
            if idx < 0 or idx >= len(self.chunks):
                continue
            out.append((self.chunks[idx], float(score)))
        return out
