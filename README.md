# DocPilot — Offline RAG Assistant (PDF Q&A with citations)

A *local/offline* RAG-style demo:
- Ingest PDFs → chunk + embed → FAISS vector search
- Answer questions using an **extractive QA model** (no API keys)
- Returns **citations** (doc_id/page/chunk)

## Quickstart

```bash
cd docpilot-rag-assistant
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn app.api:app --reload --port 8000
```

## Use

### 1) Ingest a PDF

```bash
curl -F "file=@/path/to/file.pdf" "http://127.0.0.1:8000/ingest/pdf"
```

### 2) Ask a question

```bash
curl -X POST "http://127.0.0.1:8000/ask?k=5" \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the attendance policy?"}'
```

## Notes
- First run will download models (SentenceTransformer + distilbert QA).
- For a "production" version, swap extractive QA for a generative LLM (OpenAI/local) and keep citations.
