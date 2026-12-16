export type Locale = "en" | "ar";
export type View = "ask" | "sources" | "graph" | "sql";

export type Workspace = {
  id: string;
  name: string;
  slug: string;
  created_at?: string | null;
};

export type Job = {
  id: string;
  source_id?: string;
  stage: string;
  status: string;
  progress: number;
  retry_count?: number;
  failure_code: string | null;
  created_at: string | null;
  started_at?: string | null;
  finished_at?: string | null;
};

export type Source = {
  id: string;
  workspace_id?: string;
  source_type: string;
  name: string;
  status: string;
  source_version: string | null;
  created_at?: string | null;
  latest_job: Job | null;
};

export type Citation = {
  evidence_id: string;
  source_id: string;
  document_id: string | null;
  label: string;
  location: Record<string, unknown>;
};

export type Evidence = {
  evidence_id: string;
  workspace_id?: string;
  source_id: string;
  document_id: string | null;
  kind: string;
  content: string;
  provenance: Record<string, unknown>;
  score: number | null;
  channel: string | null;
};

export type EvidenceDetail = Evidence & {
  source_name?: string;
  document_name?: string | null;
  structured_payload?: Record<string, unknown> | null;
  language?: string | null;
};

export type QueryStep = {
  sequence: number;
  stage: string;
  status: string;
  duration_ms: number | null;
  summary: string | null;
  error_code: string | null;
  metadata: Record<string, unknown>;
};

export type QueryRun = {
  run_id: string;
  trace_id: string;
  workspace_id: string;
  conversation_id: string;
  question: string;
  status: string;
  answer_status: string | null;
  answer: string | null;
  citations: Citation[];
  evidence: Evidence[];
  steps: QueryStep[];
  created_at: string | null;
  finished_at: string | null;
};

export type QueryEvent = {
  run_id: string;
  sequence: number;
  timestamp: string;
  event: string;
  payload: Record<string, unknown>;
};

export type GraphNode = {
  entity_id: string;
  entity_type: string;
  canonical_name: string;
  business_id: string | null;
  depth: number;
};

export type GraphEdge = {
  relationship_id: string;
  subject_entity_id: string;
  object_entity_id: string;
  predicate: string;
  confidence: number;
  evidence_ids: string[];
};

export type Graph = {
  workspace_id: string;
  nodes: GraphNode[];
  edges: GraphEdge[];
  truncated: boolean;
};

export type SQLSourceResponse = {
  source_id: string;
  status: string;
  database: string;
  schema_name: string;
  tables: string[];
  inspected_at: string;
};

export type HealthState = "checking" | "healthy" | "degraded";
