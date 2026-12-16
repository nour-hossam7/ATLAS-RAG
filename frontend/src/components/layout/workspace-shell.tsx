"use client";

import { FormEvent, useState } from "react";

type EvidenceItem = {
  evidence_id: string;
  workspace_id: string;
  source_id: string;
  document_id: string | null;
  kind: string;
  text: string;
  provenance: Record<string, unknown>;
  score: number | null;
  channel: string | null;
};

type Citation = {
  evidence_id: string;
  label: string;
};

type AskResponse = {
  request_id: string;
  trace_id: string;
  workspace_id: string;
  status: string;
  answer_status: "supported" | "insufficient" | "conflicting";
  answer: string;
  citations: Citation[];
  evidence: EvidenceItem[];
  plan_status: string;
  plan_intent: string;
  operations: string[];
  failures: Array<{ channel: string; error: string }>;
};

const navigation = [
  { label: "Ask ATLAS", active: true },
  { label: "Evidence", active: false },
  { label: "Graph", active: false },
  { label: "SQL", active: false },
];

export function WorkspaceShell() {
  const [question, setQuestion] = useState("");
  const [locale, setLocale] = useState<"en" | "ar">("en");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<AskResponse | null>(null);
  const [selectedEvidence, setSelectedEvidence] = useState<EvidenceItem | null>(null);
  const [events, setEvents] = useState<string[]>([]);

  async function submitQuestion(event: FormEvent) {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) return;

    setLoading(true);
    setError("");
    setSelectedEvidence(null);
    setEvents(["request.accepted", "planning.completed"]);

    const apiUrl = process.env.NEXT_PUBLIC_ATLAS_API_URL || "http://localhost:8000";
    const requestId = crypto.randomUUID();
    try {
      const socketUrl = `${apiUrl.replace(/^http/, "ws")}/api/v1/ws/ask/${requestId}`;
      const socket = new WebSocket(socketUrl);
      socket.onmessage = (message) => {
        try {
          const payload = JSON.parse(message.data);
          setEvents((current) => [...current, payload.event]);
        } catch {
          // Ignore malformed non-application events.
        }
      };

      const response = await fetch(`${apiUrl}/api/v1/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: trimmed, workspace_id: null }),
      });
      if (!response.ok) {
        throw new Error(`Backend returned ${response.status}`);
      }
      const data = (await response.json()) as AskResponse;
      setResult(data);
      setEvents((current) => [...current, "validation.completed", "final.answer"]);
      socket.close();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The request could not be completed.");
    } finally {
      setLoading(false);
    }
  }

  const isRtl = locale === "ar";

  return (
    <main className="workspace-shell" dir={isRtl ? "rtl" : "ltr"}>
      <aside className="sidebar" aria-label="Workspace navigation">
        <a className="brand" href="#ask" aria-label="ATLAS RAG home">
          <span className="brand-mark" aria-hidden="true">A</span>
          <span className="brand-copy"><strong>ATLAS</strong><small>KNOWLEDGE WORKSPACE</small></span>
        </a>
        <div className="workspace-label">WORKSPACE</div>
        <nav className="nav-list" aria-label="Main navigation">
          {navigation.map((item) => (
            <a
              key={item.label}
              href={item.active ? "#ask" : "#evidence"}
              className={`nav-item${item.active ? " nav-item-active" : ""}`}
              aria-current={item.active ? "page" : undefined}
            >
              <span className="nav-dot" aria-hidden="true" />
              {item.label}
              {!item.active && <span className="nav-pending">Ready</span>}
            </a>
          ))}
        </nav>
        <div className="sidebar-footer">
          <span className="footer-orb" aria-hidden="true" />
          <div><strong>ATLAS RAG</strong><small>Local-first by design</small></div>
        </div>
      </aside>

      <section className="main-panel" id="ask">
        <header className="topbar">
          <div className="breadcrumbs"><span>Workspace</span><span className="crumb-separator">/</span><strong>Ask ATLAS</strong></div>
          <div className="topbar-meta">
            <button
              type="button"
              className="environment-tag locale-toggle"
              onClick={() => setLocale(locale === "en" ? "ar" : "en")}
            >
              {locale === "en" ? "العربية" : "English"}
            </button>
            <span className="avatar" aria-label="Single-user workspace">A</span>
          </div>
        </header>

        <div className="ask-layout">
          <section className="ask-column">
            <div className="welcome-kicker"><span className="kicker-line" /> ASK YOUR WORKSPACE</div>
            <h1>{locale === "ar" ? "اسأل بياناتك بثقة." : "Ask with evidence."}</h1>
            <p className="intro">
              {locale === "ar"
                ? "استخدم قاعدة المعرفة المحلية للحصول على إجابات موثقة بالإنجليزية والعربية."
                : "Search local documents and structured data, with citations tied to real evidence."}
            </p>

            <form className="ask-form" onSubmit={submitQuestion}>
              <label htmlFor="question">{locale === "ar" ? "السؤال" : "Question"}</label>
              <textarea
                id="question"
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                placeholder={locale === "ar" ? "ما المدة المتاحة لإرجاع المنتج؟" : "What order value qualifies for free standard delivery?"}
                disabled={loading}
              />
              <button type="submit" disabled={loading || !question.trim()}>
                {loading ? "Reasoning…" : "Ask ATLAS"}
              </button>
            </form>

            {error && <div className="error-panel" role="alert">{error}</div>}

            {result && (
              <article className="answer-card">
                <div className="answer-heading">
                  <span className={`answer-status answer-status-${result.answer_status}`}>
                    {result.answer_status}
                  </span>
                  <span className="trace-label">Trace {result.trace_id.slice(0, 8)}</span>
                </div>
                <p>{result.answer}</p>
                {result.citations.length > 0 && (
                  <div className="citations">
                    {result.citations.map((citation) => (
                      <button
                        type="button"
                        key={citation.evidence_id}
                        onClick={() => setSelectedEvidence(
                          result.evidence.find((item) => item.evidence_id === citation.evidence_id) || null
                        )}
                      >
                        [{citation.label}]
                      </button>
                    ))}
                  </div>
                )}
              </article>
            )}

            {selectedEvidence && (
              <article className="evidence-detail" id="evidence">
                <div className="evidence-heading">
                  <strong>Evidence detail</strong>
                  <button type="button" onClick={() => setSelectedEvidence(null)}>Close</button>
                </div>
                <p>{selectedEvidence.text}</p>
                <dl>
                  <div><dt>Source</dt><dd>{selectedEvidence.kind}</dd></div>
                  <div><dt>Evidence ID</dt><dd>{selectedEvidence.evidence_id}</dd></div>
                  <div><dt>Provenance</dt><dd>{JSON.stringify(selectedEvidence.provenance)}</dd></div>
                </dl>
              </article>
            )}
          </section>

          <aside className="execution-column">
            <div className="execution-card">
              <div className="execution-title">Execution</div>
              {result ? (
                <>
                  <div className="operation-row"><span>Intent</span><strong>{result.plan_intent}</strong></div>
                  {result.operations.map((operation) => (
                    <div className="operation-row" key={operation}><span>{operation}</span><strong>completed</strong></div>
                  ))}
                  {result.failures.map((failure) => (
                    <div className="operation-row operation-failed" key={failure.channel}>
                      <span>{failure.channel}</span><strong>{failure.error}</strong>
                    </div>
                  ))}
                </>
              ) : (
                <p className="empty-copy">Submit a question to view actual execution steps.</p>
              )}
              {events.length > 0 && (
                <div className="event-list">
                  {events.map((event, index) => <span key={`${event}-${index}`}>{event}</span>)}
                </div>
              )}
            </div>

            {result && (
              <div className="evidence-list" id="evidence-list">
                <div className="execution-title">Evidence</div>
                {result.evidence.length === 0 ? (
                  <p className="empty-copy">No evidence was selected.</p>
                ) : result.evidence.map((item) => (
                  <button type="button" key={item.evidence_id} onClick={() => setSelectedEvidence(item)}>
                    <span>{item.kind}</span>
                    <strong>{item.text.slice(0, 90)}{item.text.length > 90 ? "…" : ""}</strong>
                  </button>
                ))}
              </div>
            )}
          </aside>
        </div>
      </section>
    </main>
  );
}
