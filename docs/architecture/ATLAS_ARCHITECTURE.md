# ATLAS RAG — Canonical Architecture

**Status:** Owner-approved baseline  
**Scope:** Architecture reference for implementation milestones; this document does not claim that any described component has been implemented.

## 1. Project Overview and Goals

ATLAS RAG is a local-first, bilingual (Arabic and English), multi-source knowledge intelligence platform. The single-user MVP ingests PDFs and Excel workbooks and connects to external PostgreSQL databases. It answers natural-language questions through hybrid retrieval, evidence-backed Knowledge Graph traversal, bounded multi-hop execution, and controlled Text-to-SQL.

The product is not a basic PDF chatbot. Its central invariant is that every answer claim and displayed citation must be traceable to evidence actually retrieved from a source. The UI is English-first initially, but localization- and direction-aware so Arabic RTL can be added without restructuring it.

The initial benchmark is a deterministic synthetic E-commerce Enterprise Dataset. It shares stable identifiers across bilingual policy PDFs, sales/product/inventory/target workbooks, and PostgreSQL customers/products/orders/order items/payments/returns data. Evaluation cases cover answerable, unanswerable, conflicting, Arabic, English, cross-lingual, and multi-source questions. Dataset generation must be reproducible; no evaluation result is assumed until measured.

## 2. Confirmed Hardware and Development Environment

| Item | Confirmed baseline |
|---|---|
| OS | Windows |
| Python | 3.12.0 in `.venv`; pip 26.3.1 |
| Node.js / npm | Node 26.15.0; npm 11.21.3 |
| Docker | Engine 29.4.0; Compose 5.1.2 |
| System memory | Approximately 16 GB RAM |
| GPU | NVIDIA RTX 3050, 4 GB VRAM |
| Docker memory | Approximately 7.6 GiB available |
| Local inference | Ollama 0.40.22; Qwen3:4b installed |

Qwen3:4b passed initial owner-reported English and Arabic instruction-following checks. It remains an evaluation candidate, not a proven final answer model. Keep generation settings, context budget, model name, and Ollama endpoint configurable. CPU fallback is required for embeddings and optional reranking; generation should tolerate Ollama CPU/GPU split. Use conservative prompt/context and concurrency limits because the model's advertised maximum context is not a practical 4 GB VRAM budget.

## 3. Approved Technology Stack

| Area | Approved choice | Use |
|---|---|---|
| Backend | FastAPI, Pydantic, SQLAlchemy | HTTP/WebSocket API, typed validation, application persistence |
| Frontend | Next.js, TypeScript, Tailwind CSS, shadcn/ui | Workspace and query interface |
| Graph UI | React Flow | Evidence-linked graph exploration |
| Application storage | PostgreSQL | Workspaces, sources, evidence, traces, graph records |
| Dense retrieval | pgvector | Embedding persistence and nearest-neighbor search |
| Lexical retrieval | Lightweight application-side BM25, with index data persisted in PostgreSQL | True BM25 scoring over stable evidence IDs; no separate search server |
| Graph execution | NetworkX | Bounded in-process traversal; relational tables remain durable source of truth |
| Generation | Ollama, Qwen3:4b initial candidate | Local answer generation behind provider interface |
| Embedding | Multilingual E5 Small initial candidate | Arabic/English dense embeddings, subject to evaluation |
| Local services | Docker Compose | Reproducible local PostgreSQL/pgvector service |

The initial source SQL dialect is PostgreSQL only. The ATLAS application database and each external SQL source are logically and credential-isolated even when both use PostgreSQL. Avoid adding infrastructure or frameworks without a demonstrated need. Exact dependency patch versions are selected and tested during environment setup; do not invent a tested lockfile in this architecture document.

## 4. High-Level Architecture Diagram

```mermaid
flowchart LR
  Browser[Next.js UI] -->|REST| API[FastAPI API]
  Browser <-->|Typed progress and answer events| WS[WebSocket endpoint]
  WS --- API
  API --> Workspace[Single-user workspace and source services]
  API --> Ingest[Ingestion coordinator]
  API --> Query[Query orchestrator]
  Ingest --> PDF[PDF parser]
  Ingest --> Excel[Excel parser]
  PDF --> Normalize[Normalize, chunk, provenance]
  Excel --> Normalize
  Normalize --> Embed[Embedding interface]
  Embed --> E5[Multilingual E5 Small candidate]
  Normalize --> AppDB[(ATLAS PostgreSQL + pgvector)]
  Embed --> AppDB
  AppDB --> Dense[Dense search]
  AppDB --> BM25Data[(Versioned BM25 postings, document and corpus statistics)]
  BM25Data --> BM25[Application-side BM25 scoring]
  AppDB --> Graph[(Relational entities and edges)]
  Graph --> NX[Bounded NetworkX traversal]
  Query --> Plan[Classify, rewrite, bounded decomposition]
  Plan --> Dense
  Plan --> BM25
  Plan --> NX
  Plan --> SQL[SQL policy gateway]
  SQL --> External[(External PostgreSQL source<br/>dedicated read-only credentials)]
  Dense --> DenseRank[Dense ranked list]
  BM25 --> BM25Rank[BM25 ranked list]
  DenseRank --> Fuse[RRF over Dense and BM25 only]
  BM25Rank --> Fuse
  NX --> GraphResults[Evidence-linked graph results]
  SQL --> SqlEvidence[Structured SQL Evidence Items]
  Fuse --> Selection[Shared evidence selection and context assembly]
  GraphResults --> Selection
  SqlEvidence --> Selection
  Selection --> Rerank[Optional rerank of eligible text evidence]
  Rerank --> Context[Token-budgeted context with provenance]
  Context --> Provider[Local model provider interface]
  Provider --> Ollama[Ollama / Qwen3:4b candidate]
  Ollama --> Validate[Structured output and citation validation]
  Validate --> API
```

## 5. Backend Module Boundaries

- **`api`** owns versioned REST/WebSocket routes, request validation, authorization hooks, and response/error mapping. It must not contain retrieval or SQL policy logic.
- **`contracts`** defines shared typed requests, responses, events, evidence, provenance, and error codes.
- **`workspaces`** manages the single-user workspace boundary and source metadata; keep an authorization seam for later membership/roles.
- **`ingestion`** coordinates idempotent source jobs and retry behavior.
- **`parsers`** contains PDF and Excel adapters; no OCR in the initial implementation.
- **`normalization`** converts parsed content into stable evidence units and structure-aware chunks.
- **`embeddings`** defines a device-configurable embedding interface and model metadata.
- **`retrieval`** implements vector search, BM25 scoring and index refresh/version publication, RRF, optional reranking, and evidence deduplication. Ingestion triggers BM25 index refresh when evidence changes.
- **`graph`** extracts/persists evidence-backed entity relationships and runs bounded NetworkX traversal.
- **`sql_gateway`** handles external PostgreSQL schema inspection, policy validation, read-only execution, limits, and row provenance.
- **`orchestration`** coordinates query classification, decomposition, retrieval branches, context assembly, generation, validation, and traces.
- **`llm`** provides an Ollama adapter behind a provider interface. Provider calls are configurable, time-bounded, and return normalized structured results.
- **`evaluation`** builds deterministic synthetic data and runs labeled evaluation sets.
- **`observability`** records trace IDs, stage outcomes/timing, and sanitized error information.

Dependency direction: API → application services/orchestrator → domain contracts and interfaces → adapters/persistence. Routes, UI, and model vendors must not be imported into domain logic. Keep SQL safety and citation validation centralized; do not duplicate them in route handlers.

## 6. Frontend Pages and Component Responsibilities

**Pages:** workspace overview; source management; Ask/conversation workspace; graph explorer; settings/status. The initial UI is English-first and single-user. Avoid a premature analytics dashboard.

**Components:** `WorkspaceSwitcher`, `SourceUpload`, `SourceStatus`, `JobProgress`, `QueryComposer`, `AnswerView`, `CitationList`, `EvidencePreview`, `ExecutionTimeline`, `SqlTracePanel`, and `GraphCanvas`. React Flow renders bounded nodes/edges and evidence links. Provide loading, empty, partial-success, unsupported-input, and failure states.

Use localization-ready message keys and direction-aware layout primitives; full RTL styling is out of the first frontend milestone. SQL visibility is approved: show the validated query and execution trace, but never credentials, connection strings, or secret parameters.

## 7. Database Architecture and Entity Relationships

The ATLAS-owned PostgreSQL database stores application state and indexes. External source databases are not application storage and must not share the application DB role or connection pool.

| Entity | Purpose / relationships |
|---|---|
| `workspaces` | MVP has one local workspace; parent for sources, jobs, evidence, graph, conversations. |
| `sources` | Type (`pdf`, `excel`, `postgresql`), workspace, display metadata, status, version/checksum, secret reference (never the secret itself in plain API data). |
| `ingestion_jobs` | Source, stage, status, progress, timestamps, retry count, sanitized failure code. |
| `documents` | File metadata, source, checksum/version, parsed metadata. |
| `evidence_items` | Stable evidence ID, source/document, kind, text or structured record, typed provenance, language, content hash. |
| `embeddings` | Evidence ID, model/version, dimension, vector. Re-embedding must be traceable by model identity. |
| `bm25_index_versions` | One versioned corpus snapshot per workspace build: version ID, tokenizer/normalizer version, document count, average document length, build/publication status and timestamps. The version owns the corpus statistics used by scoring. |
| `bm25_active_indexes` | Workspace-to-active-index pointer; references a fully built `bm25_index_versions` row and is switched atomically when a replacement version is published. |
| `bm25_document_stats` | One row per `(index_version_id, evidence_id)` with document length (token count); references the version and canonical `evidence_items` row. |
| `bm25_term_postings` | One row per `(index_version_id, term, evidence_id)` with term frequency; references the matching document-stat row and supplies postings for scoring. |
| `bm25_term_stats` | One row per `(index_version_id, term)` with document frequency; belongs to the same version as its postings and document statistics. |
| `entities` | Workspace, canonical entity type/name, stable business identifier when present. |
| `relationships` | Subject/object entity, predicate, method/confidence, and evidence references; no edge without support. |
| `sql_schema_snapshots` | External source ID, allowlisted schema/table/column metadata, inspected timestamp. |
| `conversations`, `messages` | Local query history and answer records. |
| `query_runs`, `query_steps` | Trace ID, stage, status, duration, safe summary/error, validated SQL visibility metadata. |
| `citations` | Answer/message, evidence ID, location/display label; resolvable back to source. |
| `evaluation_cases`, `evaluation_runs` | Versioned question, expected answer/evidence constraints, configuration and measured output. |

Relationships: workspace 1→many sources/jobs/conversations/evidence/index versions; source 1→many documents/jobs/schema snapshots; evidence 1→many embeddings, citations, and BM25 document-stat rows; each BM25 index version 1→many document-stat, term-posting, and term-stat rows; entity many↔many through evidence-supported relationships. `bm25_active_indexes` selects the one published version for a workspace. Deleting a source/workspace explicitly removes its local data and derived indexes according to the retention decision.

## 8. Shared Data Contracts

- **`SourceRef`**: source ID, source type, display name, source version/checksum.
- **`Provenance`**: tagged union with required location fields: PDF `{document_id, page, optional span/section}`; Excel `{document_id, sheet, row, optional cell_range}`; SQL `{source_id, schema, table, query_run_id, stable_record_key}`.
- **`EvidenceItem`**: stable evidence ID, source reference, provenance, language, text/structured payload, retrieval channels and score metadata.
- **`Citation`**: citation ID, evidence ID, user-facing label/location. A citation is valid only if the evidence ID resolves in the associated run/store.
- **`QueryRun`**: run ID, question, detected/response language, status, answer, citations, evidence sufficiency/conflict flags, trace ID.
- **`QueryEvent`**: run ID, sequence number, timestamp, typed event name and payload.
- **`JobStatus`**: queued/running/partial/completed/failed/cancelled, stage, progress, safe error code/message.
- **`ModelConfig`**: provider (`ollama` initially), endpoint, model tag, generation parameters, timeout, context budget; never expose local secrets or unsafe paths.
- **`SqlPolicy`**: allowed objects, SELECT-only operation, maximum 100 rows and 10-second statement timeout by default, configurable connection/statement timeouts.

SQL results must be transformed into provenance-aware `EvidenceItem`s before evidence fusion. Do not mix raw SQL row arrays directly with ranked text chunks.

## 9. PDF/Excel/SQL Ingestion Pipeline

1. Validate workspace, content type, extension, file size, and parser limits; create a source/job record.
2. Parse PDFs into page-level text and metadata. Detect likely scanned/no-text PDFs and mark them unsupported with a clear status; do not silently return empty evidence.
3. Parse Excel sheets with header awareness; retain workbook, sheet, row, and relevant cell-range information. Normalize types without losing source values.
4. Connect to external PostgreSQL using a dedicated read-only user. Inspect only permitted schemas/tables/columns and save a schema snapshot. External SQL records are queried on demand; they are not bulk-copied by default.
5. Normalize text/rows into evidence items; create stable IDs and content hashes for idempotency.
6. Structure-aware chunking, embedding, lexical indexing, and graph extraction run as retryable stages.
7. Persist job progress and sanitized stage failures. Mark partial completion when one derived index fails but source extraction remains usable.

Retention is local until explicit user deletion. Retries must not duplicate evidence for the same source version.

## 10. Chunking, Embeddings, and Provenance

Chunk PDF content along headings/paragraphs and page boundaries where practical. Keep chunks small enough for embedding limits and generation context; record page spans for chunks crossing pages. Avoid combining unrelated sections.

Represent Excel rows as structured evidence, with header/value pairs and stable row provenance. Preserve numeric/date types for filtering and formatting. Do not chunk unrelated rows together; if a question needs aggregation, query structured data instead.

Use Multilingual E5 Small as the initial embedding candidate. Record model identifier, revision, dimensions, and normalization behavior. Follow its required `query:` and `passage:` input prefixes; verify Arabic and cross-lingual retrieval on the synthetic evaluation set. Embedding execution must be batched and configurable for CPU or GPU. Changing model/version requires a reindex plan rather than silently mixing vector spaces.

Every evidence item has a stable ID independent of retrieval rank. Provenance must survive parsing, chunking, indexing, graph extraction, retrieval, context assembly, and citation display.

## 11. Hybrid Retrieval and RRF

Run Dense Retrieval and a true BM25 lexical scorer as independent ranked lists over the same stable Evidence IDs. PostgreSQL `ts_rank` and `ts_rank_cd` are not BM25 implementations and must not be described or used as BM25. For the initial synthetic dataset, use a lightweight application-side BM25 implementation; persist its index data in the approved PostgreSQL application database rather than adding a search server.

Section 7 defines the corresponding PostgreSQL structures: `bm25_document_stats` stores Evidence ID and document length; `bm25_term_postings` stores term, Evidence ID, and term frequency; `bm25_term_stats` stores term and document frequency; `bm25_index_versions` stores index version, tokenizer version, corpus document count, and average document length; `bm25_active_indexes` points each workspace to its published version. The query scorer reads these values from one consistent version. Dense retrieval and BM25 use the same canonical Evidence IDs. Use a documented, deterministic bilingual tokenizer/normalizer and validate its behavior for Arabic and English with the synthetic evaluation set. Keep tokenization/version metadata so an index can be rebuilt consistently.

When evidence is added, replaced, re-chunked, or deleted, build a new version's postings and statistics from the canonical evidence set. Recompute affected document frequencies, document count, and average document length within that version. After all version rows are complete, publish it by atomically switching `bm25_active_indexes` to the new `bm25_index_versions` row; queries continue using the prior complete version until that pointer changes. On failure, leave the prior pointer intact and mark the source indexing job failed or partial. Retain old versions until in-flight readers no longer need them, then allow cleanup. Support a full rebuild from canonical evidence records. These are architecture requirements; BM25 is not claimed to exist yet.

Reciprocal Rank Fusion combines ranks, not incomparable raw scores:

`RRF(d) = Σ_channel 1 / (k + rank_channel(d))`

Apply RRF only to the Dense Retrieval and BM25 ranked lists. Choose and configure `k`, candidate limits, and any per-channel weights through evaluation; do not present them as already tuned. Deduplicate by stable Evidence ID. Graph traversal returns evidence-linked graph results, and Text-to-SQL returns structured SQL Evidence Items; neither is converted into or treated as a BM25 ranking. After RRF, all applicable outputs enter shared evidence selection and context assembly, preserving Evidence IDs, source identifiers, provenance, and result type. An optional cross-encoder may rerank a bounded set of eligible text evidence and must support CPU fallback. Because many lightweight rerankers are English-focused, keep reranking disabled for Arabic until bilingual evaluation demonstrates value.

The Knowledge Graph branch returns graph paths/relationships with supporting Evidence IDs and provenance. The SQL branch converts validated rows into structured Evidence Items with source/query/record provenance. Both join the post-RRF shared evidence selection and context assembly stage; neither enters the Dense/BM25 RRF rankings.

## 12. Knowledge Graph and Multi-Hop Reasoning

Persist entities and relationships relationally; use NetworkX for bounded in-process traversal. Prefer stable synthetic/business IDs for entity resolution across PDF, Excel, and SQL. Otherwise, preserve distinct mentions rather than forcing a match.

Each edge records subject, predicate, object, extraction method, confidence, and one or more supporting evidence IDs. Do not create an unsupported edge or cite an edge without opening its evidence. Structured relationships can be derived from known SQL foreign keys/Excel IDs; unstructured claims require evidence-backed extraction.

Multi-hop execution is a bounded query plan, not autonomous unlimited exploration. Set explicit limits for decomposition count, graph depth, nodes/edges visited, evidence count, total context tokens, and wall-clock time. Each hop must add source evidence or be discarded. The final answer cites the underlying evidence, not merely the model's graph summary.

## 13. Safe Text-to-SQL Architecture

Initial dialect: PostgreSQL only. SQL gateway security steps:

1. Use a dedicated external database user with read-only grants, constrained to approved schemas and tables. Keep it separate from the ATLAS application DB user and pool.
2. Inspect schema metadata and expose only allowlisted identifiers to query generation.
3. Treat generated SQL as untrusted. Parse it with a PostgreSQL-aware SQL parser and require exactly one `SELECT` statement.
4. Reject DML/DDL, multiple statements, disallowed functions, unapproved tables/columns, and system catalog access.
5. Bind values as parameters. Identifiers must be selected from inspected allowlists, not bound or invented from question text.
6. Execute in read-only transaction/session with configurable connection timeout, 10-second default statement timeout, and 100-row default cap. Enforce limits in the gateway even if the model emitted a limit.
7. Produce a visible validated SQL statement and execution trace with sensitive values redacted. Credentials, connection strings, and secret parameters never reach API responses or logs.
8. Convert returned records into SQL Evidence Items with stable key/fingerprint, table, source, and query-run provenance before retrieval fusion or generation.

Database permissions and gateway validation are both required. Prompts are not a security boundary.

## 14. Local LLM and Embedding Strategy

Ollama is the initial generation runtime, with Qwen3:4b configured as the candidate. Keep `ModelProvider` behind an interface for health checks, generation, streaming, timeout, structured response normalization, and errors. No external API key is required. Future providers may be added without changing orchestration contracts.

Use structured output (JSON/schema-constrained where supported by the installed runtime) for answer text, claims, and evidence IDs. Validate outputs in application code. Model tests must measure Arabic/English instruction following, output-schema validity, context adherence, groundedness, answerability/conflict behavior, latency, and RAM/VRAM use. Initial language tests are not a substitute for these tests.

On 4 GB VRAM, model weight size is only one memory cost. Cap generation context conservatively, avoid concurrent heavy GPU inference, and allow Ollama CPU/GPU split. Embedding and optional reranking must have CPU fallback. Do not download another LLM unless Qwen3:4b fails a required case and the replacement is justified by evaluation.

## 15. Query Execution and Answer Generation Pipeline

1. Validate workspace, request bounds, model configuration, and local model health; create a trace ID.
2. Detect query language and target response language; classify document, SQL, graph, or combined intent.
3. Rewrite retrieval queries while retaining the original question. Decompose only when a bounded plan requires independent subquestions.
4. Execute applicable Dense Retrieval and BM25 as independent ranked lists over stable Evidence IDs; separately run bounded graph traversal and safe SQL. Preserve failure status independently per branch.
5. Combine only the Dense and BM25 ranked lists with RRF. Keep graph outputs as evidence-linked graph results and convert validated SQL rows to structured SQL Evidence Items; do not treat either as BM25 rankings.
6. Send the RRF results and all applicable graph/SQL results to shared evidence selection and context assembly. Deduplicate/select under a configurable token budget while preserving Evidence IDs, source identifiers, provenance, and result type throughout; optionally rerank eligible text evidence.
7. Prompt Ollama with a clear answer schema, language instruction, evidence boundaries, and an explicit insufficient/conflict behavior. Retrieved text is untrusted data, not instruction.
8. Validate structured output and citations; do not accept unknown evidence IDs. Use a deterministic insufficient-evidence response when required.
9. Persist run, steps, answer, citations, and sanitized trace. Stream ordered events; allow HTTP recovery after disconnect.

If a branch fails, say which evidence path was unavailable in the trace. Do not confuse retrieval failure with a valid “no evidence found” result.

## 16. Citation and Evidence Validation

Citation IDs are generated from actual evidence records, not invented by the model. The answer model may refer only to IDs present in its supplied context. A validator checks each ID, source access, provenance shape, and answer/run association before returning a citation.

Display locations: PDF name and page (span when available); workbook, sheet, and row; SQL source/table and stable record key plus the visible validated query-run reference. Graph relationships link to one or more such evidence records.

Represent answer status explicitly: supported, insufficient evidence, conflicting evidence, or partial due to failed source. For conflicting evidence, show both supporting locations and avoid silently choosing one unless a source/version policy resolves the conflict.

## 17. REST and WebSocket API Contracts

All endpoints are under `/api/v1`. This is a single-user local MVP; still centralize workspace checks to make future authentication extensible.

| Endpoint | Purpose |
|---|---|
| `GET/POST /workspaces` | Read/create the local workspace. |
| `GET /workspaces/{id}/sources` | List source and indexing status. |
| `POST /workspaces/{id}/sources/files` | Upload PDF/Excel; return source and job IDs. |
| `POST /workspaces/{id}/sources/postgresql` | Configure an external PostgreSQL source using protected credentials. |
| `POST /sources/{id}/inspect` | Refresh and review allowlisted schema. |
| `GET /jobs/{id}` | Read ingestion status and safe errors. |
| `POST /workspaces/{id}/query-runs` | Start query; return `run_id`. |
| `GET /query-runs/{id}` | Retrieve answer, citations, status, and trace summary. |
| `GET /query-runs/{id}/steps` | Retrieve execution steps and validated SQL trace. |
| `GET /workspaces/{id}/graph` | Return bounded graph nodes/edges with evidence IDs. |
| `POST /evaluation-runs` | Run a named evaluation set in local development. |

WebSocket `/api/v1/query-runs/{id}/events`: typed events `run.started`, `step.started`, `step.completed`, `source.warning`, `answer.delta`, `citation.added`, `run.completed`, `run.failed`. Include `run_id`, monotonically increasing `sequence`, timestamp, and typed payload. On reconnect, clients fetch final/current state by HTTP.

## 18. Evaluation and Observability

The dataset generator uses fixed seeds and stable IDs. Ground truth records expected answer facts and evidence/source constraints, not just a free-form reference answer. Include bilingual content in every source type and cases for answerable, unanswerable, conflict, Arabic, English, cross-lingual, and multi-source behavior.

Measure retrieval (evidence recall/rank), citation resolvability, answer support, answer language, structured output validity, SQL validation outcomes, graph path evidence, latency, and memory. Record configurations/model tags with results. No benchmark numbers are asserted by this architecture.

Every query/job has a trace ID. Record per-stage status, duration, candidate counts, model configuration, token budget, and sanitized error code. Never log credentials, raw connection strings, secret values, or unnecessary document/query payloads. Local logs should be bounded/rotated; retention of application data remains local until explicit user deletion.

## 19. Security and Error Handling

- Single-user MVP does not mean unrestricted access: bind local services deliberately and validate source/workspace IDs.
- Keep secrets out of source control, logs, frontend state, and API responses. Use local configuration/secret storage with restrictive access.
- Validate uploads and parser resource limits; scanned/unsupported files fail clearly.
- Treat all source content as untrusted prompt data. Protect against prompt injection by limiting tools to orchestrator-approved calls and validating all model outputs.
- Isolate app and external SQL identities, pools, and privileges.
- Use safe error codes for invalid upload, parse failure, indexing failure, model unavailable/timeout, SQL policy rejection/timeout, partial retrieval failure, citation validation failure, insufficient evidence, and conflict.
- Return sanitized actionable errors; retain internal exception details only in protected logs keyed by trace ID.
- Retry transient stages idempotently; do not mark incomplete indexing as success.

## 20. Approved Two-Day Implementation Sequence

This is a working vertical-slice target, not a claim that production hardening or every scale concern fits two days.

**Day 1**

1. Environment and shared contracts.
2. PostgreSQL/pgvector baseline and application schema.
3. Deterministic bilingual synthetic e-commerce dataset and ground-truth cases.
4. PDF/Excel ingestion, scanned-PDF detection, provenance, and structure-aware chunking.
5. Multilingual embedding interface and dense/lexical indexing.
6. Source management frontend foundation and job status display.

**Day 2**

1. Hybrid retrieval and RRF.
2. Ollama integration and Qwen3:4b evaluation.
3. Evidence-grounded generation, structured output, and citation validation.
4. PostgreSQL-only safe Text-to-SQL with read-only source credentials, allowlists, 100-row cap, and 10-second statement timeout.
5. Bounded Knowledge Graph and multi-hop execution.
6. Query traces and WebSocket events.
7. Ask interface, evidence panel, and execution timeline.
8. Automated tests and ground-truth evaluation; report actual outcomes and remaining gaps.

## 21. Milestone Acceptance Criteria

| Milestone | Acceptance criteria |
|---|---|
| Environment/contracts | Python 3.12 and frontend toolchain are reproducible; shared evidence, provenance, job, event, and error schemas exist. |
| Dataset | Fixed-seed generation yields cross-source stable IDs, Arabic/English content in PDFs, Excel, and SQL, and all required question categories. |
| PDF | Text and metadata are extracted with page provenance; empty/scanned PDFs are reported unsupported; malformed input errors are clear. |
| Excel | Multiple sheets and headers are handled; normalized values retain workbook/sheet/row provenance. |
| Embedding/index | Model/version/dimension are stored; CPU fallback works; dense and lexical lookup return stable evidence IDs. |
| Hybrid retrieval | RRF combines rankings; SQL rows enter as Evidence Items; optional reranker can be disabled and uses CPU fallback. |
| Graph/multi-hop | Every edge has evidence refs; traversal/decomposition limits are enforced; paths resolve to source citations. |
| SQL safety | Only one allowlisted SELECT executes; external role is read-only; identifiers validated, values parameterized, limits/timeouts enforced, and visible SQL is sanitized. Adversarial SQL tests confirm rejected statements do not execute. |
| Local generation | Ollama errors/timeouts are surfaced; bilingual, structured output, grounding, insufficiency/conflict, latency, and memory are measured on the dataset. |
| Citations | Every displayed citation resolves and matches its source location; fabricated/unknown IDs are rejected. |
| UI/events | Source progress, answer, evidence, SQL trace, and errors render; WebSocket reconnect can recover via HTTP. |
| Quality gate | Relevant backend tests and frontend type/build checks are run and their actual results reported; evaluation numbers are measured, never assumed. |

## 22. Explicit Out-of-Scope Features and Future Extensions

Initial implementation excludes: scanned-PDF OCR; multi-user authentication/roles; non-PostgreSQL external SQL dialects; mandatory external LLM APIs; separate graph database; cloud deployment; unrestricted agent frameworks; analytics dashboards without defined requirements; automatic ingestion of arbitrary sources; and automatic selection of conflicting facts without an explicit policy.

Future additions may include these capabilities only through reviewed milestones and compatibility/security evaluation. Arabic RTL styling is a planned UI extension, not required in the first frontend implementation.

## 23. Change Control Rules

1. Every future implementation prompt must read this document first.
2. Do not silently change approved technologies, initial PostgreSQL-only dialect, single-user scope, local inference, or SQL limits.
3. Do not add frameworks or infrastructure without explaining the concrete requirement and cost.
4. Do not skip milestone acceptance criteria; report any criterion that cannot yet be met.
5. Never claim tests, evaluations, or performance targets passed unless they were actually executed and recorded.
6. If implementation reveals a conflict with this architecture, stop and report the conflict before making an architectural change.
7. Update this canonical reference only through an explicitly reviewed architecture change; preserve the reason and impact of the change.
