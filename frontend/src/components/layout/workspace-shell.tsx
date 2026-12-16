"use client";

import { ChangeEvent, FormEvent, useCallback, useEffect, useMemo, useState } from "react";

type Locale = "en" | "ar";
type View = "ask" | "sources" | "graph" | "sql";

type Workspace = { id: string; name: string; slug: string };
type Job = { id: string; stage: string; status: string; progress: number; failure_code: string | null; created_at: string | null };
type Source = { id: string; source_type: string; name: string; status: string; source_version: string | null; latest_job: Job | null };
type Citation = { evidence_id: string; source_id: string; document_id: string | null; label: string; location: Record<string, unknown> };
type Evidence = { evidence_id: string; source_id: string; document_id: string | null; kind: string; content: string; provenance: Record<string, unknown>; score: number | null; channel: string | null };
type QueryStep = { sequence: number; stage: string; status: string; duration_ms: number | null; summary: string | null; error_code: string | null; metadata: Record<string, unknown> };
type QueryRun = { run_id: string; trace_id: string; workspace_id: string; conversation_id: string; question: string; status: string; answer_status: string | null; answer: string | null; citations: Citation[]; evidence: Evidence[]; steps: QueryStep[]; created_at: string | null; finished_at: string | null };
type QueryEvent = { run_id: string; sequence: number; timestamp: string; event: string; payload: Record<string, unknown> };
type Graph = { workspace_id: string; nodes: Array<{ entity_id: string; entity_type: string; canonical_name: string; business_id: string | null; depth: number }>; edges: Array<{ relationship_id: string; subject_entity_id: string; object_entity_id: string; predicate: string; confidence: number; evidence_ids: string[] }>; truncated: boolean };

const API = (process.env.NEXT_PUBLIC_ATLAS_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

const copy = {
  en: {
    workspace: "Workspace", ask: "Ask ATLAS", sources: "Sources", graph: "Knowledge graph", sql: "SQL evidence",
    local: "Local knowledge workspace", askTitle: "Answers with evidence.", intro: "Ask across your policies, workbooks, and connected business data. Every citation opens its source location.",
    question: "Your question", placeholder: "What is the returns window for a sealed item?", submit: "Run query", running: "Working…",
    history: "Recent questions", answer: "Answer", evidence: "Evidence used", execution: "Execution timeline", noAnswer: "Choose a previous run or ask a question to see its answer.",
    noEvidence: "No evidence was selected for this run.", citation: "Open source location", sourceManager: "Sources & jobs", upload: "Upload PDF or Excel", uploading: "Uploading and indexing…", noSources: "No sources yet. Upload a searchable PDF or an .xlsx workbook to begin.",
    graphTitle: "Evidence-backed relationships", graphEmpty: "No graph relationships are available in this workspace yet.", graphHint: "Choose an entity to explore its bounded neighborhood.", sqlTitle: "Structured source results", sqlEmpty: "This run did not execute a SQL step or return structured records.",
    loading: "Loading workspace…", apiError: "The API could not be reached.", locale: "العربية", all: "All", refresh: "Refresh", details: "Evidence detail", close: "Close", connectSql: "Connect local SQL source",
    supported: "Supported", insufficient: "Insufficient evidence", conflicting: "Conflicting evidence", partial: "Partial result", failed: "Run failed", clarification: "Needs clarification", queued: "Queued", noRun: "No query selected",
  },
  ar: {
    workspace: "مساحة العمل", ask: "اسأل أطلس", sources: "المصادر", graph: "الرسم المعرفي", sql: "أدلة SQL",
    local: "مساحة معرفة محلية", askTitle: "إجابات تستند إلى الأدلة.", intro: "اسأل عبر السياسات وملفات العمل وبيانات الأعمال المتصلة. يفتح كل استشهاد موقع مصدره.",
    question: "سؤالك", placeholder: "ما مدة إرجاع منتج مختوم؟", submit: "تنفيذ السؤال", running: "جارٍ التنفيذ…",
    history: "الأسئلة الأخيرة", answer: "الإجابة", evidence: "الأدلة المستخدمة", execution: "مراحل التنفيذ", noAnswer: "اختر نتيجة سابقة أو اطرح سؤالاً لعرض الإجابة.",
    noEvidence: "لم يتم اختيار أدلة لهذه النتيجة.", citation: "فتح موقع المصدر", sourceManager: "المصادر والمهام", upload: "رفع PDF أو Excel", uploading: "جارٍ الرفع والفهرسة…", noSources: "لا توجد مصادر بعد. ارفع ملف PDF قابلاً للبحث أو مصنف xlsx للبدء.",
    graphTitle: "علاقات مرتبطة بالأدلة", graphEmpty: "لا توجد علاقات في الرسم المعرفي ضمن هذه المساحة بعد.", graphHint: "اختر كياناً لاستكشاف العلاقات المحيطة المحدودة.", sqlTitle: "نتائج المصدر المنظّمة", sqlEmpty: "لم تنفذ هذه النتيجة خطوة SQL أو تُرجع سجلات منظّمة.",
    loading: "جارٍ تحميل مساحة العمل…", apiError: "تعذر الاتصال بواجهة API.", locale: "English", all: "الكل", refresh: "تحديث", details: "تفاصيل الدليل", close: "إغلاق", connectSql: "ربط مصدر SQL المحلي",
    supported: "مدعومة", insufficient: "الأدلة غير كافية", conflicting: "أدلة متعارضة", partial: "نتيجة جزئية", failed: "فشل التنفيذ", clarification: "بحاجة إلى توضيح", queued: "في قائمة الانتظار", noRun: "لم يتم اختيار استعلام",
  },
} as const;

function statusLabel(status: string | null | undefined, t: (typeof copy)[Locale]) {
  const labels: Record<string, string> = {
    supported: t.supported, insufficient: t.insufficient, conflicting: t.conflicting,
    partial: t.partial, failed: t.failed, error: t.failed, clarification: t.clarification, queued: t.queued,
  };
  return labels[status || ""] || status || t.noRun;
}

function locationText(value: Record<string, unknown>) {
  const kind = value.kind;
  if (kind === "pdf") return `PDF · page ${value.page}${typeof value.start_char === "number" ? ` · chars ${value.start_char}–${value.end_char}` : ""}`;
  if (kind === "excel") return `${value.workbook} · ${value.sheet} · row ${value.row_start} · ${(value.cell_references as string[] | undefined)?.join(", ") || ""}`;
  if (kind === "sql") return `${value.source_database} · ${value.schema}.${value.table} · ${value.stable_record_key}`;
  return JSON.stringify(value);
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API}${path}`, init);
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      detail = body.detail?.message || body.detail?.code || detail;
    } catch { /* use status text */ }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export function WorkspaceShell() {
  const [locale, setLocale] = useState<Locale>("en");
  const [view, setView] = useState<View>("ask");
  const [workspace, setWorkspace] = useState<Workspace | null>(null);
  const [sources, setSources] = useState<Source[]>([]);
  const [runs, setRuns] = useState<QueryRun[]>([]);
  const [currentRun, setCurrentRun] = useState<QueryRun | null>(null);
  const [events, setEvents] = useState<QueryEvent[]>([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [selectedEvidence, setSelectedEvidence] = useState<Evidence | null>(null);
  const [graph, setGraph] = useState<Graph | null>(null);
  const [graphStart, setGraphStart] = useState("");

  const t = copy[locale];

  const loadWorkspace = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const workspaces = await requestJson<Workspace[]>("/api/v1/workspaces");
      const selected = workspaces[0] || await requestJson<Workspace>("/api/v1/workspaces", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: "Local Workspace", slug: "default" }),
      });
      setWorkspace(selected);
      const [sourceList, history] = await Promise.all([
        requestJson<Source[]>(`/api/v1/workspaces/${selected.id}/sources`),
        requestJson<QueryRun[]>(`/api/v1/workspaces/${selected.id}/query-runs?limit=30`),
      ]);
      setSources(sourceList);
      setRuns(history);
      if (currentRun) {
        const refreshed = history.find((run) => run.run_id === currentRun.run_id);
        if (refreshed) setCurrentRun(refreshed);
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : t.apiError);
    } finally {
      setLoading(false);
    }
  }, [currentRun, t.apiError]);

  useEffect(() => { void loadWorkspace(); }, []); // initial local workspace discovery

  async function refreshGraph(startEntityId?: string) {
    if (!workspace) return;
    const suffix = startEntityId ? `?start_entity_id=${encodeURIComponent(startEntityId)}` : "";
    try {
      setGraph(await requestJson<Graph>(`/api/v1/workspaces/${workspace.id}/graph${suffix}`));
      setError("");
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : t.apiError);
    }
  }

  useEffect(() => { if (view === "graph" && workspace) void refreshGraph(graphStart || undefined); }, [view, workspace, graphStart]);

  async function selectRun(run: QueryRun) {
    setCurrentRun(run);
    setSelectedEvidence(null);
    try {
      const full = await requestJson<QueryRun>(`/api/v1/query-runs/${run.run_id}`);
      setCurrentRun(full);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : t.apiError);
    }
  }

  async function openEvidence(evidenceId: string) {
    if (!workspace) return;
    try {
      const detail = await requestJson<Record<string, unknown>>(`/api/v1/workspaces/${workspace.id}/evidence/${evidenceId}`);
      const existing = currentRun?.evidence.find((item) => item.evidence_id === evidenceId);
      setSelectedEvidence({
        evidence_id: evidenceId,
        source_id: String(detail.source_id),
        document_id: detail.document_id ? String(detail.document_id) : null,
        kind: String(detail.kind),
        content: String(detail.content),
        provenance: detail.provenance as Record<string, unknown>,
        score: existing?.score ?? null,
        channel: existing?.channel ?? null,
      });
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : t.apiError);
    }
  }

  async function pollRun(runId: string): Promise<QueryRun> {
    for (let attempt = 0; attempt < 360; attempt += 1) {
      const run = await requestJson<QueryRun>(`/api/v1/query-runs/${runId}`);
      setCurrentRun(run);
      setRuns((current) => [run, ...current.filter((item) => item.run_id !== runId)]);
      if (["completed", "partial", "failed"].includes(run.status)) return run;
      await new Promise((resolve) => window.setTimeout(resolve, 1000));
    }
    throw new Error(locale === "ar" ? "انتهت مهلة انتظار النتيجة." : "Timed out while waiting for the query run.");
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
      const accepted = await requestJson<{ run_id: string }>(`/api/v1/workspaces/${workspace.id}/query-runs`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: question.trim() }),
      });
      let streamActive = true;
      let eventCursor = 0;
      const socketRef: { current: WebSocket | null } = { current: null };
      let resolveSocketOpen: (() => void) | undefined;
      const socketOpened = new Promise<void>((resolve) => { resolveSocketOpen = resolve; });
      const connectEvents = () => {
        if (!streamActive) return;
        socketRef.current = new WebSocket(`${API.replace(/^http/, "ws")}/api/v1/query-runs/${accepted.run_id}/events?after=${eventCursor}`);
        const activeSocket = socketRef.current;
        activeSocket.onopen = () => resolveSocketOpen?.();
        activeSocket.onmessage = (message) => {
          try {
            const item = JSON.parse(message.data) as QueryEvent;
            eventCursor = Math.max(eventCursor, item.sequence);
            setEvents((current) => current.some((event) => event.sequence === item.sequence) ? current : [...current, item].sort((a, b) => a.sequence - b.sequence));
            if (["run.completed", "run.failed", "run.recovered"].includes(item.event)) streamActive = false;
          } catch { /* malformed frames are ignored; HTTP remains authoritative */ }
        };
        activeSocket.onclose = () => {
          if (streamActive) window.setTimeout(connectEvents, 350);
        };
        activeSocket.onerror = () => activeSocket.close();
      };
      connectEvents();
      await Promise.race([socketOpened, new Promise<void>((resolve) => window.setTimeout(resolve, 1200))]);
      const finalRun = await pollRun(accepted.run_id);
      setCurrentRun(finalRun);
      streamActive = false;
      if (socketRef.current && socketRef.current.readyState < WebSocket.CLOSING) socketRef.current.close();
      setQuestion("");
      const updated = await requestJson<QueryRun[]>(`/api/v1/workspaces/${workspace.id}/query-runs?limit=30`);
      setRuns(updated);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : t.apiError);
    } finally {
      setRunning(false);
    }
  }

  async function uploadFiles(event: ChangeEvent<HTMLInputElement>) {
    if (!workspace || !event.target.files?.length) return;
    const files = Array.from(event.target.files);
    setUploading(true);
    setError("");
    try {
      for (const file of files) {
        const excel = file.name.toLowerCase().endsWith(".xlsx");
        const contentType = excel ? "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" : "application/pdf";
        await requestJson(`/api/v1/workspaces/${workspace.id}/sources/files`, {
          method: "POST",
          headers: { "Content-Type": contentType, "X-Filename": file.name },
          body: file,
        });
      }
      await loadWorkspace();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : t.apiError);
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  }

  async function connectSqlSource() {
    if (!workspace) return;
    setError("");
    try {
      await requestJson(`/api/v1/workspaces/${workspace.id}/sources/postgresql`, { method: "POST" });
      await loadWorkspace();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : t.apiError);
    }
  }

  const graphPositions = useMemo(() => {
    if (!graph?.nodes.length) return new Map<string, { x: number; y: number }>();
    const radius = Math.min(148, 28 * graph.nodes.length);
    return new Map(graph.nodes.map((node, index) => {
      const angle = (2 * Math.PI * index) / graph.nodes.length - Math.PI / 2;
      return [node.entity_id, { x: 250 + radius * Math.cos(angle), y: 180 + radius * Math.sin(angle) }];
    }));
  }, [graph]);

  const sqlEvidence = currentRun?.evidence.filter((item) => item.kind === "sql_record") || [];
  const rtl = locale === "ar";

  return (
    <main className="workspace-shell" dir={rtl ? "rtl" : "ltr"}>
      <aside className="sidebar" aria-label={t.workspace}>
        <a className="brand" href="#home" aria-label="ATLAS RAG home">
          <span className="brand-mark" aria-hidden="true">A</span>
          <span className="brand-copy"><strong>ATLAS</strong><small>{t.local.toUpperCase()}</small></span>
        </a>
        <div className="workspace-switcher">
          <span className="workspace-label">{t.workspace}</span>
          <strong>{workspace?.name || "ATLAS"}</strong>
          <small>{sources.length} {rtl ? "مصادر" : "sources"}</small>
        </div>
        <nav className="nav-list" aria-label="Main navigation">
          {(["ask", "sources", "graph", "sql"] as View[]).map((key) => (
            <button key={key} type="button" onClick={() => setView(key)} className={`nav-item ${view === key ? "nav-item-active" : ""}`} aria-current={view === key ? "page" : undefined}>
              <span className={`nav-icon nav-icon-${key}`} aria-hidden="true" />{t[key]}
            </button>
          ))}
        </nav>
        <div className="sidebar-section-title">{t.history}</div>
        <div className="run-history">
          {runs.slice(0, 8).map((run) => (
            <button key={run.run_id} type="button" className={`history-item ${currentRun?.run_id === run.run_id ? "history-selected" : ""}`} onClick={() => void selectRun(run)}>
              <span>{run.question}</span><small>{statusLabel(run.answer_status || run.status, t)}</small>
            </button>
          ))}
          {!runs.length && !loading && <p className="sidebar-empty">{rtl ? "ستظهر الاستعلامات هنا" : "Your query runs appear here."}</p>}
        </div>
        <div className="sidebar-footer"><span className="footer-orb" /><div><strong>ATLAS RAG</strong><small>{t.local}</small></div></div>
      </aside>

      <section className="main-panel" id="home">
        <header className="topbar">
          <div className="breadcrumbs"><span>{workspace?.name || t.workspace}</span><span className="crumb-separator">/</span><strong>{t[view]}</strong></div>
          <div className="topbar-meta">
            <span className="connection-state"><i />{rtl ? "محلي" : "Local"}</span>
            <button type="button" className="environment-tag locale-toggle" onClick={() => setLocale(rtl ? "en" : "ar")} aria-label="Change interface language">{t.locale}</button>
            <span className="avatar" aria-label="Single-user workspace">A</span>
          </div>
        </header>

        <div className="page-content">
          {error && <div className="error-panel" role="alert"><strong>{rtl ? "تعذر إكمال الطلب" : "Something went wrong"}</strong><span>{error}</span><button type="button" onClick={() => void loadWorkspace()}>{t.refresh}</button></div>}
          {loading ? <div className="loading-panel" role="status"><span className="spinner" />{t.loading}</div> : null}

          {view === "ask" && !loading && (
            <div className="ask-layout">
              <section className="ask-column">
                <div className="welcome-kicker"><span className="kicker-line" />{t.ask.toUpperCase()}</div>
                <h1>{t.askTitle}</h1>
                <p className="intro">{t.intro}</p>
                <form className="ask-form" onSubmit={submitQuestion}>
                  <div className="form-heading"><label htmlFor="question">{t.question}</label><span>{workspace?.slug || "local"}</span></div>
                  <textarea id="question" value={question} onChange={(event) => setQuestion(event.target.value)} placeholder={t.placeholder} disabled={running} maxLength={4000} />
                  <div className="form-footer"><span>{question.length}/4000</span><button type="submit" disabled={running || !question.trim() || !workspace}>{running ? <><span className="button-spinner" />{t.running}</> : <>{t.submit}<span aria-hidden="true">↗</span></>}</button></div>
                </form>

                {currentRun ? (
                  <article className="answer-card">
                    <div className="answer-heading"><span className={`answer-status answer-status-${currentRun.answer_status || currentRun.status}`}>{statusLabel(currentRun.answer_status || currentRun.status, t)}</span><span className="trace-label">{currentRun.trace_id.slice(0, 12)}</span></div>
                    <h2>{t.answer}</h2><p className="answer-text" dir="auto">{currentRun.answer || (running ? t.running : t.noAnswer)}</p>
                    {currentRun.citations.length > 0 && <div className="citation-block"><div className="section-label">{t.evidence}</div><div className="citations">{currentRun.citations.map((citation) => <button type="button" key={citation.evidence_id} onClick={() => void openEvidence(citation.evidence_id)}><span className="citation-index">↗</span><span><strong>{citation.label}</strong><small>{locationText(citation.location)}</small></span></button>)}</div></div>}
                    {currentRun.status === "partial" && <p className="partial-note">{rtl ? "تعذر إكمال بعض مراحل الاسترجاع؛ راجع الخط الزمني." : "Some execution stages were unavailable. Review the timeline for details."}</p>}
                  </article>
                ) : <div className="welcome-card"><div className="welcome-card-mark">✳</div><div><span className="section-label">{t.local}</span><h2>{t.noAnswer}</h2><p>{t.noEvidence}</p></div><span className="welcome-card-count">01</span></div>}

                {selectedEvidence && <article className="evidence-detail"><div className="evidence-heading"><div><span className="section-label">{t.details}</span><strong>{selectedEvidence.kind.replaceAll("_", " ")}</strong></div><button type="button" onClick={() => setSelectedEvidence(null)}>{t.close}</button></div><p dir="auto">{selectedEvidence.content}</p><dl><div><dt>Evidence ID</dt><dd>{selectedEvidence.evidence_id}</dd></div><div><dt>Source</dt><dd>{selectedEvidence.source_id}</dd></div><div><dt>{rtl ? "الموقع" : "Location"}</dt><dd>{locationText(selectedEvidence.provenance)}</dd></div><div><dt>{rtl ? "القناة" : "Channel"}</dt><dd>{selectedEvidence.channel || selectedEvidence.kind}</dd></div></dl></article>}
              </section>
              <aside className="execution-column">
                <div className="execution-card"><div className="panel-heading"><div><span className="section-label">{t.execution}</span><h2>{currentRun ? statusLabel(currentRun.status, t) : t.noRun}</h2></div><span className={`status-led ${running ? "status-led-running" : ""}`} /></div>
                  {running && events.length ? <ol className="event-timeline">{events.map((item) => <li key={`${item.run_id}-${item.sequence}`}><span className="timeline-dot" /><div><strong>{item.event.replaceAll(".", " · ")}</strong><small>{Object.entries(item.payload).filter(([key]) => key === "operation" || key === "status" || key === "duration_ms" || key === "evidence_count").map(([key, value]) => `${key}: ${value}`).join(" · ") || new Date(item.timestamp).toLocaleTimeString()}</small></div></li>)}</ol> : currentRun?.steps.length ? <ol className="event-timeline">{currentRun.steps.map((step) => <li key={step.sequence}><span className={`timeline-dot timeline-${step.status}`} /><div><strong>{step.stage.replaceAll("_", " ")}</strong><small>{step.summary || step.status}{step.duration_ms != null ? ` · ${step.duration_ms} ms` : ""}{step.error_code ? ` · ${step.error_code}` : ""}</small></div></li>)}</ol> : <p className="empty-copy">{running ? t.running : t.noRun}</p>}
                </div>
                <div className="evidence-list"><div className="panel-heading"><div><span className="section-label">{t.evidence}</span><h2>{currentRun?.evidence.length || 0} {rtl ? "عناصر" : "items"}</h2></div><span className="evidence-count">{currentRun?.citations.length || 0} cites</span></div>
                  {currentRun?.evidence.length ? currentRun.evidence.map((item) => <button type="button" key={item.evidence_id} onClick={() => void openEvidence(item.evidence_id)}><span className="evidence-kind">{item.channel || item.kind.replaceAll("_", " ")}</span><strong dir="auto">{item.content.slice(0, 130)}{item.content.length > 130 ? "…" : ""}</strong><small>{item.score != null ? `score ${item.score.toFixed(3)} · ` : ""}{item.source_id.slice(0, 8)}</small></button>) : <p className="empty-copy">{t.noEvidence}</p>}
                </div>
              </aside>
            </div>
          )}

          {view === "sources" && !loading && <section className="view-page"><div className="view-intro"><div><div className="welcome-kicker"><span className="kicker-line" />ATLAS / SOURCES</div><h1>{t.sourceManager}</h1><p className="intro">{rtl ? "أدر ملفات PDF وExcel وحالة مراحل استخراجها وفهرستها." : "Manage your policy and workbook sources and follow extraction and indexing progress."}</p></div><div className="source-actions"><button type="button" className="secondary-button" onClick={() => void connectSqlSource()}>{t.connectSql}</button><label className={`upload-button ${uploading ? "upload-disabled" : ""}`}>{uploading ? t.uploading : t.upload}<input type="file" accept=".pdf,.xlsx,application/pdf,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" multiple disabled={uploading || !workspace} onChange={uploadFiles} /></label></div></div>
            <div className="source-toolbar"><span>{sources.length} {rtl ? "مصادر" : "sources"}</span><button type="button" onClick={() => void loadWorkspace()}>{t.refresh} ↻</button></div>
            {sources.length ? <div className="source-grid">{sources.map((source) => <article className="source-card" key={source.id}><div className="source-card-top"><span className={`file-icon file-${source.source_type}`}>{source.source_type === "postgresql" ? "DB" : source.source_type.toUpperCase()}</span><span className={`job-status job-${source.latest_job?.status || source.status}`}>{source.latest_job?.status || source.status}</span></div><h2>{source.name}</h2><p>{source.source_type === "pdf" ? "Portable Document Format" : source.source_type === "excel" ? "Excel workbook" : "PostgreSQL source"}</p><div className="source-card-footer"><span>{source.latest_job ? `${source.latest_job.stage.replaceAll("_", " ")} · ${source.latest_job.progress}%` : source.status}</span><span>{source.latest_job?.failure_code || source.source_version || "—"}</span></div>{source.latest_job && <div className="progress-track"><span style={{ width: `${source.latest_job.progress}%` }} /></div>}</article>)}</div> : <div className="empty-state"><span className="empty-symbol">＋</span><h2>{t.noSources}</h2><p>{rtl ? "يتم استخراج النص والموقع المرجعي، ثم إنشاء فهرس البحث." : "Text, source locations, and retrieval indexes are prepared during upload."}</p><label className="upload-button">{t.upload}<input type="file" accept=".pdf,.xlsx" multiple onChange={uploadFiles} /></label></div>}
          </section>}

          {view === "graph" && !loading && <section className="view-page"><div className="view-intro"><div><div className="welcome-kicker"><span className="kicker-line" />ATLAS / GRAPH</div><h1>{t.graphTitle}</h1><p className="intro">{t.graphHint}</p></div><div className="graph-controls"><select aria-label="Starting entity" value={graphStart} onChange={(event) => setGraphStart(event.target.value)}><option value="">{rtl ? "الكيان الأول" : "First available entity"}</option>{graph?.nodes.map((node) => <option key={node.entity_id} value={node.entity_id}>{node.canonical_name}</option>)}</select><button type="button" onClick={() => void refreshGraph(graphStart || undefined)}>{t.refresh}</button></div></div>
            {graph?.nodes.length ? <><div className="graph-canvas"><svg viewBox="0 0 500 360" role="img" aria-label={t.graphTitle}>{graph.edges.map((edge) => { const a = graphPositions.get(edge.subject_entity_id); const b = graphPositions.get(edge.object_entity_id); return a && b ? <g key={edge.relationship_id}><line x1={a.x} y1={a.y} x2={b.x} y2={b.y} className="graph-edge"/><text x={(a.x + b.x) / 2} y={(a.y + b.y) / 2 - 8} className="graph-edge-label">{edge.predicate}</text></g> : null; })}{graph.nodes.map((node) => { const point = graphPositions.get(node.entity_id)!; return <g key={node.entity_id}><circle cx={point.x} cy={point.y} r="24" className="graph-node"/><text x={point.x} y={point.y + 43} textAnchor="middle" className="graph-node-label">{node.canonical_name.slice(0, 24)}</text></g>; })}</svg><div className="graph-legend"><span>{graph.nodes.length} {rtl ? "كيانات" : "entities"}</span><span>{graph.edges.length} {rtl ? "علاقات" : "relationships"}</span>{graph.truncated && <span>{rtl ? "النتيجة محدودة" : "Bounded result"}</span>}</div></div><div className="relationship-list">{graph.edges.map((edge) => <article key={edge.relationship_id}><span>{graph.nodes.find((node) => node.entity_id === edge.subject_entity_id)?.canonical_name}</span><strong>{edge.predicate}</strong><span>{graph.nodes.find((node) => node.entity_id === edge.object_entity_id)?.canonical_name}</span><div>{edge.evidence_ids.map((id) => <button type="button" key={id} onClick={() => void openEvidence(id)}>Evidence ↗</button>)}</div></article>)}</div></> : <div className="empty-state"><span className="empty-symbol">◎</span><h2>{t.graphEmpty}</h2><p>{rtl ? "تظهر العلاقات بعد توافر سجلات منظّمة مرتبطة بأدلة المصدر." : "Relationships appear when persisted structured records provide supported links."}</p></div>}
          </section>}

          {view === "sql" && !loading && <section className="view-page"><div className="view-intro"><div><div className="welcome-kicker"><span className="kicker-line" />ATLAS / SQL</div><h1>{t.sqlTitle}</h1><p className="intro">{rtl ? "تعرض هذه الصفحة الأدلة المنظّمة وملخص التنفيذ الآمن." : "Review structured records returned through the read-only SQL gateway. Query parameters and credentials are never shown."}</p></div><button type="button" onClick={() => currentRun && void selectRun(currentRun)} disabled={!currentRun}>{t.refresh}</button></div>
            {currentRun?.steps.some((step) => step.stage === "text_to_sql") ? <div className="sql-summary"><span className="sql-lock">✓</span><div><span className="section-label">{rtl ? "بوابة للقراءة فقط" : "READ-ONLY GATEWAY"}</span><h2>{rtl ? "تم التحقق من استعلام SQL وتنفيذه" : "Validated SQL step executed"}</h2><p>{currentRun.steps.filter((step) => step.stage === "text_to_sql").map((step) => step.summary || step.status).join(" · ")}</p></div></div> : null}
            {sqlEvidence.length ? <div className="sql-records">{sqlEvidence.map((item) => <article key={item.evidence_id}><div><span className="evidence-kind">SQL RECORD</span><h2>{locationText(item.provenance)}</h2></div><pre>{item.content}</pre><button type="button" onClick={() => void openEvidence(item.evidence_id)}>{rtl ? "تفاصيل الدليل" : "Open evidence details"} ↗</button></article>)}</div> : <div className="empty-state"><span className="empty-symbol">⌘</span><h2>{t.sqlEmpty}</h2><p>{rtl ? "ستظهر السجلات المرجعية هنا عندما تتطلب الخطة تحليلاً منظّماً." : "Records and their stable provenance appear here when a query plan requires structured analysis."}</p></div>}
          </section>}

          <footer className="page-footer"><span>ATLAS RAG · {t.local}</span><span>Evidence IDs · provenance preserved</span></footer>
        </div>
      </section>
    </main>
  );
}
