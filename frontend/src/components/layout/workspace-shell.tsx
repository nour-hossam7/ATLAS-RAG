"use client";

import { FormEvent, useCallback, useEffect, useState } from "react";

import { EvidenceDrawer } from "@/components/evidence/evidence-drawer";
import { Sidebar } from "@/components/layout/sidebar";
import { Topbar } from "@/components/layout/topbar";
import { AlertIcon, CheckIcon, CloseIcon } from "@/components/ui/icons";
import { AskView } from "@/components/views/ask-view";
import { GraphView } from "@/components/views/graph-view";
import { SourcesView } from "@/components/views/sources-view";
import { SqlView } from "@/components/views/sql-view";
import {
  attachPostgresqlSource,
  buildEventsWebSocketUrl,
  createQueryRun,
  createWorkspace,
  fetchHealth,
  getEvidenceDetail,
  getGraph,
  getJob,
  getQueryRun,
  inspectPostgresqlSource,
  listQueryRuns,
  listSources,
  listWorkspaces,
  uploadSourceFile,
} from "@/lib/api";
import { copy, localeSettings } from "@/lib/locale";
import type {
  EvidenceDetail,
  Graph,
  HealthState,
  Locale,
  QueryEvent,
  QueryRun,
  Source,
  View,
  Workspace,
} from "@/lib/types";

function slugify(value: string): string {
  return value
    .toLowerCase()
    .trim()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60);
}

export function WorkspaceShell() {
  const [locale, setLocale] = useState<Locale>("en");
  const [view, setView] = useState<View>("ask");
  const [health, setHealth] = useState<HealthState>("checking");
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [workspace, setWorkspace] = useState<Workspace | null>(null);
  const [sources, setSources] = useState<Source[]>([]);
  const [runs, setRuns] = useState<QueryRun[]>([]);
  const [currentRun, setCurrentRun] = useState<QueryRun | null>(null);
  const [events, setEvents] = useState<QueryEvent[]>([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [connectingSql, setConnectingSql] = useState(false);
  const [inspectingSourceId, setInspectingSourceId] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [toast, setToast] = useState("");
  const [selectedEvidence, setSelectedEvidence] = useState<EvidenceDetail | null>(null);
  const [loadingEvidence, setLoadingEvidence] = useState(false);
  const [graph, setGraph] = useState<Graph | null>(null);
  const [graphStart, setGraphStart] = useState("");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [createOpen, setCreateOpen] = useState(false);
  const [newWsName, setNewWsName] = useState("");
  const [newWsSlug, setNewWsSlug] = useState("");
  const [slugEdited, setSlugEdited] = useState(false);
  const [creatingWs, setCreatingWs] = useState(false);

  const t = copy[locale];
  const rtl = locale === "ar";

  useEffect(() => {
    const settings = localeSettings[locale];
    document.documentElement.lang = settings.language;
    document.documentElement.dir = settings.direction;
  }, [locale]);

  const checkHealth = useCallback(async () => {
    try {
      const res = await fetchHealth();
      setHealth(res.status === "ok" ? "healthy" : "degraded");
    } catch {
      setHealth("degraded");
    }
  }, []);

  const loadWorkspaceData = useCallback(
    async (target: Workspace, preserveCurrentRunId?: string | null) => {
      const [sourceList, history] = await Promise.all([
        listSources(target.id),
        listQueryRuns(target.id, 30),
      ]);
      setSources(sourceList);
      setRuns(history);
      if (preserveCurrentRunId) {
        const refreshed = history.find((r) => r.run_id === preserveCurrentRunId);
        if (refreshed) setCurrentRun(refreshed);
      }
    },
    [],
  );

  const loadWorkspace = useCallback(
    async (preferredId?: string) => {
      setLoading(true);
      setError("");
      try {
        await checkHealth();
        let all = await listWorkspaces();
        if (!all.length) {
          const created = await createWorkspace("Local Workspace", "default");
          all = [created];
        }
        setWorkspaces(all);
        const selected =
          (preferredId && all.find((item) => item.id === preferredId)) ||
          (workspace && all.find((item) => item.id === workspace.id)) ||
          all[0];
        setWorkspace(selected);
        await loadWorkspaceData(selected, currentRun?.run_id);
      } catch (caught) {
        setError(caught instanceof Error ? caught.message : t.apiError);
      } finally {
        setLoading(false);
      }
    },
    [checkHealth, currentRun?.run_id, loadWorkspaceData, t.apiError, workspace],
  );

  useEffect(() => {
    void loadWorkspace();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function switchWorkspace(next: Workspace) {
    setWorkspace(next);
    setSources([]);
    setRuns([]);
    setCurrentRun(null);
    setEvents([]);
    setSelectedEvidence(null);
    setGraph(null);
    setGraphStart("");
    setError("");
    setLoading(true);
    try {
      await loadWorkspaceData(next);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : t.apiError);
    } finally {
      setLoading(false);
    }
  }

  async function handleCreateWorkspace(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const name = newWsName.trim();
    const slug = (newWsSlug.trim() || slugify(name)).toLowerCase();
    if (!name || !slug || creatingWs) return;
    setCreatingWs(true);
    setError("");
    try {
      const created = await createWorkspace(name, slug);
      setCreateOpen(false);
      setNewWsName("");
      setNewWsSlug("");
      setSlugEdited(false);
      setWorkspaces((prev) => [...prev, created]);
      await switchWorkspace(created);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : t.apiError);
    } finally {
      setCreatingWs(false);
    }
  }

  const refreshGraph = useCallback(
    async (startEntityId?: string) => {
      if (!workspace) return;
      try {
        setGraph(await getGraph(workspace.id, startEntityId));
        setError("");
      } catch (caught) {
        setError(caught instanceof Error ? caught.message : t.apiError);
      }
    },
    [t.apiError, workspace],
  );

  useEffect(() => {
    if (view === "graph" && workspace) {
      void refreshGraph(graphStart || undefined);
    }
  }, [view, workspace, graphStart, refreshGraph]);

  // Poll active ingestion jobs if any are queued/running
  useEffect(() => {
    if (!workspace) return;
    const activeJobs = sources
      .map((s) => s.latest_job)
      .filter((j) => j && (j.status === "queued" || j.status === "running"));
    if (!activeJobs.length) return;

    const timer = window.setTimeout(async () => {
      try {
        await Promise.all(activeJobs.map((job) => getJob(job!.id)));
        await loadWorkspaceData(workspace, currentRun?.run_id);
      } catch {
        /* ignore transient poll failures */
      }
    }, 1500);
    return () => window.clearTimeout(timer);
  }, [workspace, sources, loadWorkspaceData, currentRun?.run_id]);

  async function selectRun(run: QueryRun) {
    setView("ask");
    setCurrentRun(run);
    setSelectedEvidence(null);
    try {
      const full = await getQueryRun(run.run_id);
      setCurrentRun(full);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : t.apiError);
    }
  }

  async function openEvidence(evidenceId: string) {
    if (!workspace) return;
    setSelectedEvidence(null);
    setLoadingEvidence(true);
    try {
      const detail = await getEvidenceDetail(workspace.id, evidenceId);
      const existing = currentRun?.evidence.find(
        (item) => item.evidence_id === evidenceId,
      );
      setSelectedEvidence({
        ...detail,
        evidence_id: evidenceId,
        score: existing?.score ?? null,
        channel: existing?.channel ?? null,
      });
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : t.apiError);
    } finally {
      setLoadingEvidence(false);
    }
  }

  async function pollRun(runId: string): Promise<QueryRun> {
    for (let attempt = 0; attempt < 360; attempt += 1) {
      const run = await getQueryRun(runId);
      setCurrentRun(run);
      setRuns((current) => [
        run,
        ...current.filter((item) => item.run_id !== runId),
      ]);
      if (["completed", "partial", "failed"].includes(run.status)) return run;
      await new Promise((resolve) => window.setTimeout(resolve, 1000));
    }
    throw new Error(t.timeoutError);
  }

  async function submitQuestion(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!workspace || !question.trim() || running) return;
    setRunning(true);
    setError("");
    setEvents([]);
    setSelectedEvidence(null);
    setCurrentRun(null);
    try {
      const accepted = await createQueryRun(workspace.id, question.trim());
      let streamActive = true;
      let eventCursor = 0;
      const socketRef: { current: WebSocket | null } = { current: null };
      let resolveSocketOpen: (() => void) | undefined;
      const socketOpened = new Promise<void>((resolve) => {
        resolveSocketOpen = resolve;
      });
      const connectEvents = () => {
        if (!streamActive) return;
        socketRef.current = new WebSocket(
          buildEventsWebSocketUrl(accepted.run_id, eventCursor),
        );
        const activeSocket = socketRef.current;
        activeSocket.onopen = () => resolveSocketOpen?.();
        activeSocket.onmessage = (message) => {
          try {
            const item = JSON.parse(message.data) as QueryEvent;
            eventCursor = Math.max(eventCursor, item.sequence);
            setEvents((current) =>
              current.some((ev) => ev.sequence === item.sequence)
                ? current
                : [...current, item].sort((a, b) => a.sequence - b.sequence),
            );
            if (
              ["run.completed", "run.failed", "run.recovered"].includes(
                item.event,
              )
            ) {
              streamActive = false;
            }
          } catch {
            /* malformed frames are ignored; HTTP remains authoritative */
          }
        };
        activeSocket.onclose = () => {
          if (streamActive) window.setTimeout(connectEvents, 350);
        };
        activeSocket.onerror = () => activeSocket.close();
      };
      connectEvents();
      await Promise.race([
        socketOpened,
        new Promise<void>((resolve) => window.setTimeout(resolve, 1200)),
      ]);
      const finalRun = await pollRun(accepted.run_id);
      setCurrentRun(finalRun);
      streamActive = false;
      if (
        socketRef.current &&
        socketRef.current.readyState < WebSocket.CLOSING
      ) {
        socketRef.current.close();
      }
      setQuestion("");
      const updated = await listQueryRuns(workspace.id, 30);
      setRuns(updated);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : t.apiError);
    } finally {
      setRunning(false);
    }
  }

  function showToast(message: string) {
    setToast(message);
    window.setTimeout(() => {
      setToast((current) => (current === message ? "" : current));
    }, 3500);
  }

  async function handleUploadFiles(files: File[]) {
    if (!workspace || !files.length) return;
    setUploading(true);
    setError("");
    try {
      for (const file of files) {
        await uploadSourceFile(workspace.id, file);
      }
      await loadWorkspaceData(workspace, currentRun?.run_id);
      showToast(t.uploadSuccess);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : t.apiError);
    } finally {
      setUploading(false);
    }
  }

  async function handleConnectSqlSource() {
    if (!workspace || connectingSql) return;
    setConnectingSql(true);
    setError("");
    try {
      await attachPostgresqlSource(workspace.id);
      await loadWorkspaceData(workspace, currentRun?.run_id);
      showToast(t.sqlConnectedToast);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : t.apiError);
    } finally {
      setConnectingSql(false);
    }
  }

  async function handleInspectSqlSource(sourceId: string) {
    if (!workspace || inspectingSourceId) return;
    setInspectingSourceId(sourceId);
    setError("");
    try {
      await inspectPostgresqlSource(sourceId);
      await loadWorkspaceData(workspace, currentRun?.run_id);
      showToast(t.schemaInspected);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : t.apiError);
    } finally {
      setInspectingSourceId(null);
    }
  }

  return (
    <main className="workspace-shell" dir={rtl ? "rtl" : "ltr"}>
      <Sidebar
        locale={locale}
        t={t}
        view={view}
        onChangeView={setView}
        workspaces={workspaces}
        activeWorkspace={workspace}
        onSelectWorkspace={(ws) => void switchWorkspace(ws)}
        onOpenCreateWorkspace={() => setCreateOpen(true)}
        sourcesCount={sources.length}
        runs={runs}
        currentRunId={currentRun?.run_id || null}
        loading={loading}
        onSelectRun={(run) => void selectRun(run)}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <section className="main-panel" id="home">
        <Topbar
          locale={locale}
          t={t}
          view={view}
          workspace={workspace}
          health={health}
          onToggleLocale={() => setLocale(rtl ? "en" : "ar")}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
        />

        <div className="page-content">
          {error && (
            <div className="error-panel" role="alert">
              <div className="error-panel-body">
                <AlertIcon width={18} height={18} />
                <strong>{t.errorTitle}:</strong>
                <span>{error}</span>
              </div>
              <button
                type="button"
                className="secondary-button"
                onClick={() => void loadWorkspace(workspace?.id)}
              >
                {t.refresh}
              </button>
            </div>
          )}

          {toast && (
            <div className="toast-banner" role="status">
              <div className="toast-banner-body">
                <CheckIcon width={16} height={16} />
                <span>{toast}</span>
              </div>
              <button
                type="button"
                className="ghost-button"
                onClick={() => setToast("")}
                aria-label={t.close}
              >
                <CloseIcon width={14} height={14} />
              </button>
            </div>
          )}

          {loading ? (
            <div className="skeleton-grid" role="status" aria-label={t.loading}>
              <div className="skeleton-card">
                <div className="skeleton-line skeleton-line-sm" />
                <div className="skeleton-line skeleton-line-lg" />
                <div className="skeleton-line skeleton-line-md" />
              </div>
              <div className="skeleton-card">
                <div className="skeleton-line" />
                <div className="skeleton-line skeleton-line-md" />
              </div>
            </div>
          ) : (
            <>
              {view === "ask" && (
                <AskView
                  t={t}
                  workspace={workspace}
                  question={question}
                  onChangeQuestion={setQuestion}
                  onSubmit={submitQuestion}
                  running={running}
                  currentRun={currentRun}
                  events={events}
                  selectedEvidenceId={selectedEvidence?.evidence_id || null}
                  onOpenEvidence={(id) => void openEvidence(id)}
                />
              )}

              {view === "sources" && (
                <SourcesView
                  t={t}
                  workspace={workspace}
                  sources={sources}
                  uploading={uploading}
                  connectingSql={connectingSql}
                  inspectingSourceId={inspectingSourceId}
                  onUploadFiles={(files) => void handleUploadFiles(files)}
                  onConnectSql={() => void handleConnectSqlSource()}
                  onInspectSql={(id) => void handleInspectSqlSource(id)}
                  onRefresh={() => void loadWorkspace(workspace?.id)}
                />
              )}

              {view === "graph" && (
                <GraphView
                  t={t}
                  graph={graph}
                  graphStart={graphStart}
                  onChangeGraphStart={setGraphStart}
                  onRefresh={() => void refreshGraph(graphStart || undefined)}
                  onOpenEvidence={(id) => void openEvidence(id)}
                />
              )}

              {view === "sql" && (
                <SqlView
                  t={t}
                  currentRun={currentRun}
                  onRefreshRun={() => currentRun && void selectRun(currentRun)}
                  onOpenEvidence={(id) => void openEvidence(id)}
                />
              )}
            </>
          )}

          <footer className="page-footer">
            <span>{t.footerLeft}</span>
            <span>{t.footerRight}</span>
          </footer>
        </div>
      </section>

      <EvidenceDrawer
        evidence={selectedEvidence}
        loading={loadingEvidence}
        t={t}
        onClose={() => setSelectedEvidence(null)}
      />

      {createOpen && (
        <>
          <div
            className="modal-backdrop"
            aria-hidden="true"
            onClick={() => setCreateOpen(false)}
          />
          <div
            className="modal-panel"
            role="dialog"
            aria-modal="true"
            aria-label={t.createWorkspace}
          >
            <div className="modal-header">
              <h2>{t.createWorkspace}</h2>
              <button
                type="button"
                className="ghost-button"
                onClick={() => setCreateOpen(false)}
                aria-label={t.close}
              >
                <CloseIcon width={16} height={16} />
              </button>
            </div>
            <form className="modal-form" onSubmit={handleCreateWorkspace}>
              <div className="field-group">
                <label htmlFor="ws-name">{t.workspaceNameLabel}</label>
                <input
                  id="ws-name"
                  className="text-input"
                  value={newWsName}
                  placeholder={t.workspaceNamePlaceholder}
                  required
                  maxLength={160}
                  onChange={(e) => {
                    const val = e.target.value;
                    setNewWsName(val);
                    if (!slugEdited) setNewWsSlug(slugify(val));
                  }}
                />
              </div>
              <div className="field-group">
                <label htmlFor="ws-slug">{t.workspaceSlugLabel}</label>
                <input
                  id="ws-slug"
                  className="text-input"
                  value={newWsSlug}
                  placeholder={t.workspaceSlugPlaceholder}
                  pattern="^[a-z0-9][a-z0-9-]{0,159}$"
                  required
                  onChange={(e) => {
                    setSlugEdited(true);
                    setNewWsSlug(e.target.value.toLowerCase());
                  }}
                />
              </div>
              <div className="modal-actions">
                <button
                  type="button"
                  className="secondary-button"
                  onClick={() => setCreateOpen(false)}
                >
                  {t.cancel}
                </button>
                <button
                  type="submit"
                  className="primary-button"
                  disabled={creatingWs || !newWsName.trim() || !newWsSlug.trim()}
                >
                  {creatingWs ? t.creating : t.createAction}
                </button>
              </div>
            </form>
          </div>
        </>
      )}
    </main>
  );
}
