# Ask My Docs

Hybrid RAG question answering over your documents, with citations, refusal and an evaluation suite.
The included rulebook is **fictional** sample data.

**Live demo:** https://ask-my-docs-beige.vercel.app

```mermaid
flowchart LR
  D[Documents] --> C[Semantic chunking] --> S[(pgvector)]
  Q[Question] --> B[BM25] --> F[Rank fusion]
  Q --> S --> F --> R[Rerank] --> A[Cited answer or I don't know]
```

## Run

With Docker (PostgreSQL + API):

    docker compose up --build

Without Docker (in-memory store):

    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn app.main:app

Then open http://127.0.0.1:8000/docs, or:

    curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"question":"What is the revaluation fee?"}'

Add your own `.md`, `.txt` or `.pdf` files to `data/` and restart.
With Docker, rebuild. Removing a file does not delete its rows; run `docker compose down -v` to reset.

## Modes

| | Offline (default) | With API key |
|---|---|---|
| Embeddings | hashed words | your embedding model |
| Answer | best matching sentence | LLM, citations required |

Copy `.env.example` to `.env` to use any OpenAI-compatible provider. Docker Compose reads it
automatically; for a local run use `uvicorn app.main:app --env-file .env`.
The eval script reads real environment variables, so export them first.
If you change `EMBED_DIM`, reset the database.

## Evaluate

    python -m pytest -q
    python -m eval.run_eval

Offline baseline, 50 questions (42 answerable, 8 unanswerable):

| Metric | Result |
|---|---|
| Retrieval hit rate (top 4) | 1.00 |
| Answer accuracy (expected phrase) | 0.905 |
| Refusal accuracy | 0.875 |

## Known limitations

- The sample set is small and the questions were written alongside it, so scores are optimistic.
- Offline mode is a baseline: it sometimes picks the wrong sentence.
- The reranker is keyword coverage. A cross-encoder would be a good upgrade.
- "Semantic" chunking is only as semantic as the embedding model.
- BM25 runs in Python over all chunks, which suits small collections only.
- No authentication or rate limiting. Add both before exposing a deployment that uses a paid key.
