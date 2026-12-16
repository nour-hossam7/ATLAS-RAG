# ATLAS RAG

ATLAS RAG is a multi-source, evidence-grounded question answering workspace. It combines PDF and Excel ingestion, local multilingual E5 embeddings, PostgreSQL/pgvector dense search, PostgreSQL-backed BM25, reciprocal-rank fusion, evidence-linked graph traversal, and validated read-only SQL queries. The application API is FastAPI; the workspace UI is Next.js with English and Arabic direction support.

## Local development

Use Python 3.12 and the repository virtual environment. Copy `.env.example` to `.env` and set the local PostgreSQL and Ollama settings for your machine. Keep `.env` private. The Docker Compose database service is intended for local development; Docker Engine must be available before starting it.

Configuration names include `ATLAS_ENVIRONMENT`, `ATLAS_LOG_LEVEL`, `ATLAS_API_PREFIX`, `ATLAS_DATABASE_URL`, `POSTGRES_PASSWORD`, `ATLAS_SOURCE_OWNER_DATABASE_URL`, `ATLAS_SOURCE_READER_DATABASE_URL`, `ATLAS_OLLAMA_BASE_URL`, and `ATLAS_OLLAMA_MODEL`. Optional model settings use the `ATLAS_EMBEDDING_` prefix. The source database uses separate read-only credentials.

```powershell
Copy-Item .env.example .env
docker compose up -d postgres
Set-Location backend
..\.venv\Scripts\python.exe -m alembic upgrade head
..\.venv\Scripts\python.exe -m uvicorn atlas_rag.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
Set-Location frontend
npm ci
npm run dev
```

The frontend runs at `http://127.0.0.1:3000`; the API runs at `http://127.0.0.1:8000`. API docs are available at `/docs`. Health check: `GET /api/v1/health`.

## Workspace API

The versioned API supports workspace listing/creation, PDF and Excel file uploads, read-only PostgreSQL source attachment and schema inspection, ingestion job status, evidence detail, bounded graph reads, and asynchronous question runs.

- `GET/POST /api/v1/workspaces`
- `GET /api/v1/workspaces/{workspace_id}/sources`
- `POST /api/v1/workspaces/{workspace_id}/sources/files`
- `POST /api/v1/workspaces/{workspace_id}/sources/postgresql`
- `GET /api/v1/sources/{source_id}/inspect`
- `GET /api/v1/jobs/{job_id}`
- `GET /api/v1/workspaces/{workspace_id}/evidence/{evidence_id}`
- `GET /api/v1/workspaces/{workspace_id}/graph`
- `POST /api/v1/ask` or `POST /api/v1/workspaces/{workspace_id}/query-runs`
- `GET /api/v1/query-runs/{run_id}` and `/steps`
- WebSocket `/api/v1/query-runs/{run_id}/events?after={sequence}`

External SQL sources use a read-only credential and an allowlisted, validated `SELECT` path; they are separate from the ATLAS application database. The configured Ollama model provides query planning and grounded generation. Local E5 embeddings use the pinned multilingual E5 Small model; retrieval works independently of a locally hosted LLM.

## Evaluation and verification

From `backend`, run the backend tests with the project interpreter:

```powershell
..\.venv\Scripts\python.exe -m pytest -q
```

Retrieval evaluation uses persisted workspace evidence and the versioned synthetic evaluation cases:

```powershell
..\.venv\Scripts\python.exe -m atlas_rag.evaluation.retrieval --workspace-id <workspace-uuid> --k 1,3,5,10
```

The latest local retrieval evaluation covered six labeled cases per method. Hybrid retrieval measured Recall@10 1.00, MRR 0.704, and NDCG@10 0.767; dense measured 1.00, 0.564, and 0.659; BM25 measured 0.833, 0.440, and 0.532. Three labeled cases could not be evaluated because expected SQL evidence was absent; two additional cases have no relevance labels. These metrics are a small synthetic-set check, not a broad quality claim.

Persisted answer and citation checks use exact questions from the same cases and do not issue model or source-database queries:

```powershell
..\.venv\Scripts\python.exe -m atlas_rag.evaluation.answers --workspace-id <workspace-uuid>
```

Latest answer checks covered one Arabic answer in an Arabic-only workspace: canonical citation integrity 1.00, expected evidence coverage 1.00, cited-evidence support for expected facts 0.50, and answer-literal support passed. The 0.50 fact score includes an expected item-condition fact that this question did not ask the answer to repeat. A separate mixed-workspace run covered two cases: the conflicting-policy case was incorrectly classified insufficient, and the unanswerable courier case was incorrectly marked supported. These deterministic checks do not establish semantic entailment, and answer-quality acceptance remains open.

## Current limitations

Scanned PDFs are reported as requiring OCR; OCR is not implemented. Retrieval evaluation is limited by missing SQL labels/evidence in the local corpus. A real Arabic EVAL-0004 query in the Arabic-only workspace returned a supported Arabic answer (14 calendar days) with a validated page citation. A real multi-hop API run joined a two-hop product/supplier graph result with returns-policy retrieval and produced two validated citations from SQL and PDF evidence. Mixed-workspace answer quality remains inconsistent: evaluation found a false insufficient result for a known policy conflict and a false supported result for an unanswerable courier question. Browser-driven interaction could not be verified because the available browser automation runtime failed to initialize; see `PROGRESS.md` for manual verification steps.
