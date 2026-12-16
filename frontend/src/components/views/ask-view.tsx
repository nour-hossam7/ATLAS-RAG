"use client";

import { FormEvent, KeyboardEvent, useState } from "react";

import {
  AlertIcon,
  ArrowUpRightIcon,
  CheckIcon,
  CopyIcon,
  SparklesIcon,
} from "@/components/ui/icons";
import { type CopyDictionary, locationText, statusLabel } from "@/lib/locale";
import type { QueryEvent, QueryRun, Workspace } from "@/lib/types";

type AskViewProps = {
  t: CopyDictionary;
  workspace: Workspace | null;
  question: string;
  onChangeQuestion: (value: string) => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
  running: boolean;
  currentRun: QueryRun | null;
  events: QueryEvent[];
  selectedEvidenceId: string | null;
  onOpenEvidence: (evidenceId: string) => void;
};

export function AskView({
  t,
  workspace,
  question,
  onChangeQuestion,
  onSubmit,
  running,
  currentRun,
  events,
  selectedEvidenceId,
  onOpenEvidence,
}: AskViewProps) {
  const [copiedAnswer, setCopiedAnswer] = useState(false);
  const [copiedTrace, setCopiedTrace] = useState(false);

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      if (!running && question.trim() && workspace) {
        event.currentTarget.form?.requestSubmit();
      }
    }
  }

  async function copyAnswer() {
    if (!currentRun?.answer) return;
    try {
      await navigator.clipboard.writeText(currentRun.answer);
      setCopiedAnswer(true);
      window.setTimeout(() => setCopiedAnswer(false), 1800);
    } catch {
      /* clipboard permission optional */
    }
  }

  async function copyTrace() {
    if (!currentRun?.trace_id) return;
    try {
      await navigator.clipboard.writeText(currentRun.trace_id);
      setCopiedTrace(true);
      window.setTimeout(() => setCopiedTrace(false), 1800);
    } catch {
      /* clipboard permission optional */
    }
  }

  const activeStatus = currentRun?.answer_status || currentRun?.status || "";
  const supportingIds = new Set(
    currentRun?.citations.map((citation) => citation.evidence_id) || [],
  );
  const retrievedCount = currentRun?.evidence.length || 0;
  const ledState = running
    ? "running"
    : currentRun?.status === "failed"
      ? "failed"
      : currentRun?.status === "completed" || currentRun?.status === "partial"
        ? "completed"
        : "idle";

  return (
    <div className="ask-layout view-enter">
      <section className="ask-column">
        <div className="ask-header">
          <div className="welcome-kicker">
            <span className="kicker-line" />
            {t.ask}
          </div>
          <h1>{t.askTitle}</h1>
          <p className="intro">{t.intro}</p>
        </div>

        <form className="ask-form" onSubmit={onSubmit}>
          <div className="form-heading">
            <label htmlFor="question">{t.question}</label>
            <span className="workspace-pill">{workspace?.slug || "local"}</span>
          </div>

          <textarea
            id="question"
            dir="auto"
            value={question}
            onChange={(event) => onChangeQuestion(event.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={t.placeholder}
            disabled={running}
            maxLength={4000}
          />

          <div className="form-footer">
            <div className="form-meta">
              <span>{question.length}/4000</span>
              <span className="shortcut-kbd">{t.shortcutHint}</span>
            </div>
            <button
              type="submit"
              className="primary-button"
              disabled={running || !question.trim() || !workspace}
            >
              {running ? (
                <>
                  <span className="button-spinner" />
                  <span>{t.running}</span>
                </>
              ) : (
                <>
                  <span>{t.submit}</span>
                  <ArrowUpRightIcon width={15} height={15} />
                </>
              )}
            </button>
          </div>
        </form>

        {!currentRun && !running && (
          <div className="starter-block">
            <span className="section-label">{t.starterTitle}</span>
            <div className="starter-chips">
              {t.starterPrompts.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  className="starter-chip"
                  onClick={() => onChangeQuestion(prompt)}
                >
                  <SparklesIcon width={14} height={14} />
                  <span dir="auto">{prompt}</span>
                </button>
              ))}
            </div>
          </div>
        )}

        {currentRun ? (
          <article className="answer-card" aria-live="polite">
            <div className="answer-heading">
              <span className={`answer-status answer-status-${activeStatus}`}>
                {statusLabel(activeStatus, t)}
              </span>

              <div className="answer-heading-actions">
                {currentRun.answer && (
                  <button
                    type="button"
                    className="ghost-button"
                    onClick={() => void copyAnswer()}
                  >
                    {copiedAnswer ? (
                      <CheckIcon width={14} height={14} />
                    ) : (
                      <CopyIcon width={14} height={14} />
                    )}
                    <span>{copiedAnswer ? t.copied : t.copyAnswer}</span>
                  </button>
                )}
                <button
                  type="button"
                  className="trace-badge"
                  title={t.copyTrace}
                  onClick={() => void copyTrace()}
                >
                  <span>{currentRun.trace_id.slice(0, 12)}</span>
                  {copiedTrace ? (
                    <CheckIcon width={12} height={12} />
                  ) : (
                    <CopyIcon width={12} height={12} />
                  )}
                </button>
              </div>
            </div>

            {currentRun.question && (
              <p className="answer-question-echo" dir="auto">
                {currentRun.question}
              </p>
            )}

            <h2>{t.answer}</h2>

            {running && !currentRun.answer ? (
              <div className="skeleton-grid">
                <div className="skeleton-line" />
                <div className="skeleton-line skeleton-line-md" />
                <div className="skeleton-line skeleton-line-sm" />
              </div>
            ) : (
              <p className="answer-text" dir="auto">
                {currentRun.answer || t.noAnswer}
              </p>
            )}

            {currentRun.citations.length > 0 && (
              <div className="citation-block">
                <span className="section-label">{t.supportingCitations}</span>
                <div className="citations">
                  {currentRun.citations.map((citation, index) => (
                    <button
                      type="button"
                      key={citation.evidence_id}
                      className="citation-chip stagger-item"
                      style={{ animationDelay: `${Math.min(index * 35, 180)}ms` }}
                      onClick={() => onOpenEvidence(citation.evidence_id)}
                    >
                      <span className="citation-index">{index + 1}</span>
                      <span className="citation-copy">
                        <strong dir="auto">{citation.label}</strong>
                        <small>{locationText(citation.location)}</small>
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {currentRun.answer_status === "insufficient" &&
              retrievedCount > 0 &&
              currentRun.citations.length === 0 && (
                <p className="retrieved-insufficient-note">
                  <AlertIcon width={16} height={16} />
                  <span>
                    {`${t.insufficientEvidencePrefix} (${retrievedCount} ${t.itemsCountLabel}): ${t.insufficientEvidenceBody}`}
                  </span>
                </p>
              )}

            {currentRun.status === "partial" && (
              <p className="partial-note">
                <AlertIcon width={16} height={16} />
                <span>{t.partialWarning}</span>
              </p>
            )}
          </article>
        ) : running ? (
          <article className="answer-card" aria-live="polite">
            <div className="answer-heading">
              <span className="answer-status answer-status-running">
                {t.running}
              </span>
            </div>
            <h2>{t.answer}</h2>
            <div className="skeleton-grid">
              <div className="skeleton-line" />
              <div className="skeleton-line skeleton-line-md" />
              <div className="skeleton-line skeleton-line-sm" />
            </div>
          </article>
        ) : (
          <div className="welcome-card">
            <div className="welcome-card-mark" aria-hidden="true">
              <SparklesIcon width={20} height={20} />
            </div>
            <div>
              <span className="section-label">{t.local}</span>
              <h2>{t.noAnswer}</h2>
              <p>{t.noEvidence}</p>
            </div>
            <span className="welcome-card-count" aria-hidden="true">
              01
            </span>
          </div>
        )}
      </section>

      <aside className="execution-column">
        <div className="execution-card">
          <div className="panel-heading">
            <div>
              <span className="section-label">{t.execution}</span>
              <h2>{currentRun ? statusLabel(currentRun.status, t) : t.noRun}</h2>
            </div>
            <span className={`status-led status-led-${ledState}`} />
          </div>

          {running && events.length > 0 ? (
            <ol className="event-timeline">
              {events.map((item) => (
                <li key={`${item.run_id}-${item.sequence}`}>
                  <span className="timeline-dot timeline-running" />
                  <div>
                    <strong>{item.event.replaceAll(".", " · ")}</strong>
                    <small>
                      {Object.entries(item.payload)
                        .filter(
                          ([key]) =>
                            key === "operation" ||
                            key === "status" ||
                            key === "duration_ms" ||
                            key === "evidence_count",
                        )
                        .map(([key, value]) => `${key}: ${value}`)
                        .join(" · ") ||
                        new Date(item.timestamp).toLocaleTimeString()}
                    </small>
                  </div>
                </li>
              ))}
            </ol>
          ) : currentRun?.steps.length ? (
            <ol className="event-timeline">
              {currentRun.steps.map((step) => (
                <li key={step.sequence}>
                  <span className={`timeline-dot timeline-${step.status}`} />
                  <div>
                    <strong>{step.stage.replaceAll("_", " ")}</strong>
                    <small>
                      {step.summary || step.status}
                      {step.duration_ms != null ? ` · ${step.duration_ms} ms` : ""}
                      {step.error_code ? ` · ${step.error_code}` : ""}
                    </small>
                  </div>
                </li>
              ))}
            </ol>
          ) : (
            <p className="empty-copy">{running ? t.running : t.noRun}</p>
          )}
        </div>

        <div className="evidence-list">
          <div className="panel-heading">
            <div>
              <span className="section-label">{t.evidence}</span>
              <h2>
                {retrievedCount} {t.retrievedCountLabel}
              </h2>
            </div>
            <span className="evidence-count">
              {currentRun?.citations.length || 0} {t.citesCountLabel}
            </span>
          </div>

          {currentRun?.evidence.length ? (
            <div className="evidence-list-items">
              {currentRun.evidence.map((item) => {
                const isSupporting = supportingIds.has(item.evidence_id);
                const roleClass = isSupporting
                  ? "evidence-role-supporting"
                  : currentRun.answer_status === "insufficient"
                    ? "evidence-role-insufficient"
                    : "evidence-role-contextual";
                const roleLabel = isSupporting
                  ? t.supportsAnswerBadge
                  : currentRun.answer_status === "insufficient"
                    ? t.retrievedNotSupportingBadge
                    : t.retrievedContextualBadge;
                return (
                  <button
                    type="button"
                    key={item.evidence_id}
                    className={`evidence-list-item ${
                      selectedEvidenceId === item.evidence_id
                        ? "evidence-list-item-active"
                        : ""
                    }`}
                    onClick={() => onOpenEvidence(item.evidence_id)}
                  >
                    <span className="evidence-item-top">
                      <span className="evidence-kind">
                        {item.channel || item.kind.replaceAll("_", " ")}
                      </span>
                      <span className={`evidence-role-pill ${roleClass}`}>
                        {roleLabel}
                      </span>
                    </span>
                    <strong dir="auto">
                      {item.content.slice(0, 140)}
                      {item.content.length > 140 ? "…" : ""}
                    </strong>
                    <small>
                      {item.score != null ? `score ${item.score.toFixed(3)} · ` : ""}
                      {item.source_id.slice(0, 8)}
                    </small>
                  </button>
                );
              })}
            </div>
          ) : (
            <p className="empty-copy">{t.noEvidence}</p>
          )}
        </div>
      </aside>
    </div>
  );
}
