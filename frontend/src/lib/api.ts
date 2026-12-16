import type {
  EvidenceDetail,
  Graph,
  Job,
  QueryRun,
  SQLSourceResponse,
  Source,
  Workspace,
} from "@/lib/types";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_ATLAS_API_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");

export async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, init);
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      detail = body.detail?.message || body.detail?.code || detail;
    } catch {
      /* fallback to status text */
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export function fetchHealth(): Promise<{ status: string }> {
  return requestJson<{ status: string }>("/api/v1/health");
}

export function listWorkspaces(): Promise<Workspace[]> {
  return requestJson<Workspace[]>("/api/v1/workspaces");
}

export function createWorkspace(name: string, slug: string): Promise<Workspace> {
  return requestJson<Workspace>("/api/v1/workspaces", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, slug }),
  });
}

export function listSources(workspaceId: string): Promise<Source[]> {
  return requestJson<Source[]>(`/api/v1/workspaces/${workspaceId}/sources`);
}

/**
 * Preserves the backend's raw binary body upload protocol with X-Filename header.
 */
export function uploadSourceFile(workspaceId: string, file: File): Promise<unknown> {
  const isExcel = file.name.toLowerCase().endsWith(".xlsx");
  const contentType = isExcel
    ? "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    : "application/pdf";
  return requestJson(`/api/v1/workspaces/${workspaceId}/sources/files`, {
    method: "POST",
    headers: {
      "Content-Type": contentType,
      "X-Filename": file.name,
    },
    body: file,
  });
}

export function attachPostgresqlSource(workspaceId: string): Promise<SQLSourceResponse> {
  return requestJson<SQLSourceResponse>(
    `/api/v1/workspaces/${workspaceId}/sources/postgresql`,
    { method: "POST" },
  );
}

export function inspectPostgresqlSource(sourceId: string): Promise<SQLSourceResponse> {
  return requestJson<SQLSourceResponse>(`/api/v1/sources/${sourceId}/inspect`, {
    method: "POST",
  });
}

export function getJob(jobId: string): Promise<Job> {
  return requestJson<Job>(`/api/v1/jobs/${jobId}`);
}

export function listQueryRuns(workspaceId: string, limit = 30): Promise<QueryRun[]> {
  return requestJson<QueryRun[]>(
    `/api/v1/workspaces/${workspaceId}/query-runs?limit=${limit}`,
  );
}

export function createQueryRun(
  workspaceId: string,
  question: string,
): Promise<{ run_id: string }> {
  return requestJson<{ run_id: string }>(
    `/api/v1/workspaces/${workspaceId}/query-runs`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    },
  );
}

export function getQueryRun(runId: string): Promise<QueryRun> {
  return requestJson<QueryRun>(`/api/v1/query-runs/${runId}`);
}

export function getEvidenceDetail(
  workspaceId: string,
  evidenceId: string,
): Promise<EvidenceDetail> {
  return requestJson<EvidenceDetail>(
    `/api/v1/workspaces/${workspaceId}/evidence/${evidenceId}`,
  );
}

export function getGraph(workspaceId: string, startEntityId?: string): Promise<Graph> {
  const suffix = startEntityId
    ? `?start_entity_id=${encodeURIComponent(startEntityId)}`
    : "";
  return requestJson<Graph>(`/api/v1/workspaces/${workspaceId}/graph${suffix}`);
}

export function buildEventsWebSocketUrl(runId: string, after: number): string {
  return `${API_BASE_URL.replace(/^http/, "ws")}/api/v1/query-runs/${runId}/events?after=${after}`;
}
