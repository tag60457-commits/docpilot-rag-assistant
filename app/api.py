from __future__ import annotations

import os
import time
from typing import List, Optional

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .ingest import ingest_pdf
from .qa import ExtractiveQA
from .rag import VectorIndex

app = FastAPI(title="DocPilot RAG Assistant", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

index = VectorIndex()
qa = ExtractiveQA()


@app.get("/health")
def health():
    return {"ok": True, "chunks": len(index.chunks)}


@app.post("/ingest/pdf")
def ingest(file: UploadFile = File(...), doc_id: Optional[str] = None):
    doc_id = doc_id or (file.filename or f"doc-{int(time.time())}")
    path = os.path.join(DATA_DIR, f"{int(time.time())}-{file.filename}")
    with open(path, "wb") as f:
        f.write(file.file.read())

    chunks = ingest_pdf(path, doc_id=doc_id)
    index.add(chunks)
    return {"doc_id": doc_id, "file": file.filename, "chunks_added": len(chunks)}


@app.post("/ask")
def ask(question: str, k: int = 5):
    t0 = time.time()
    hits = index.search(question, k=k)
    contexts: List[str] = [c.text for c, _ in hits]
    pred = qa.answer(question, contexts)

    citations = [
        {
            "doc_id": c.doc_id,
            "page": c.page,
            "chunk_id": c.chunk_id,
            "score": score,
            "text": c.text[:400] + ("..." if len(c.text) > 400 else ""),
        }
        for (c, score) in hits
    ]

    return {
        "question": question,
        "answer": pred.get("answer", "I don't know."),
        "confidence": float(pred.get("score", 0.0)),
        "latency_ms": int((time.time() - t0) * 1000),
        "citations": citations,
    }
