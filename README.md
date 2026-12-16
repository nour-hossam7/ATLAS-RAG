# ELORA

**Your Knowledge. One Intelligence.**
*Connect knowledge. Discover answers. Think deeper.*

ELORA is an intelligent, local-first, bilingual (Arabic and English), multi-source knowledge and reasoning platform. It combines PDF and Excel ingestion, local multilingual E5 embeddings, PostgreSQL/pgvector dense search, PostgreSQL-backed BM25, reciprocal-rank fusion, evidence-linked graph traversal, and validated read-only SQL queries. The application API is FastAPI (`atlas_rag`); the workspace UI is Next.js with English and Arabic direction support.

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

External SQL sources use a read-only credential and an allowlisted, validated `SELECT` path; they are separate from the ELORA application database. The configured Ollama model provides query planning and grounded generation. Local E5 embeddings use the pinned multilingual E5 Small model; retrieval works independently of a locally hosted LLM.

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

The persisted answer/citation evaluator now reports source-citation integrity, expected-evidence coverage, answer-status counts, insufficient/conflict classification rates, expected-fact coverage in cited evidence, and literal support separately. For the mixed workspace, EVAL-0009 and EVAL-0010: citation integrity was 1.00 (two canonical citations for the conflict answer; the insufficient answer correctly had no citations), expected-evidence coverage was 1.00 for EVAL-0009, expected-fact coverage was 1.00 for its three lexical facts, conflict classification passed, and the unanswerable insufficient classification passed. For Arabic EVAL-0004 in its isolated workspace, citation integrity and expected-evidence coverage were 1.00; expected-fact coverage was 0.50 because the case also lists an item-condition fact beyond the question. These are deterministic lexical checks, not semantic entailment or a complete hallucination detector.

## Current limitations

Scanned PDFs are reported as requiring OCR; OCR is not implemented. Retrieval evaluation is limited by missing SQL labels/evidence in the local corpus. Real Ollama runs verified Arabic EVAL-0004 as supported with a Page 1 citation; EVAL-0009 as conflicting with both policy citations; and EVAL-0010 as insufficient with no citations. A real multi-hop run traversed two graph hops, used the graph result as a dependency for policy retrieval, and returned three canonical citations across both SQL product records and the returns policy. The Next.js production build and API/UI connectivity pass. Browser interaction could not be verified because browser automation failed to initialize in this environment; manual verification remains pending in `PROGRESS.md`.
