"use client";

import { useState } from "react";

import {
  AlertIcon,
  ArrowUpRightIcon,
  RefreshIcon,
  ShieldCheckIcon,
  SqlIcon,
} from "@/components/ui/icons";
import { type CopyDictionary, locationText } from "@/lib/locale";
import type { Evidence, QueryRun } from "@/lib/types";

type SqlViewProps = {
  t: CopyDictionary;
  currentRun: QueryRun | null;
  onRefreshRun: () => void;
  onOpenEvidence: (evidenceId: string) => void;
};

function tryParseJsonRecord(raw: string): Record<string, unknown> | null {
  try {
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
  } catch {
    /* non-JSON fallback */
  }
  return null;
}

function SqlRecordCard({
  item,
  cited,
  t,
  onOpenEvidence,
}: {
  item: Evidence;
  cited: boolean;
  t: CopyDictionary;
  onOpenEvidence: (evidenceId: string) => void;
}) {
  const parsed = tryParseJsonRecord(item.content);
  const [showRaw, setShowRaw] = useState(!parsed);

  return (
    <article className="sql-record-card">
      <div className="sql-record-header">
        <div>
          <div className="evidence-item-top">
            <span className="evidence-kind">{t.sqlRecordLabel}</span>
            <span
              className={`evidence-role-pill ${
                cited
                  ? "evidence-role-supporting"
                  : "evidence-role-insufficient"
              }`}
            >
              {cited ? t.sqlRecordCitedBadge : t.sqlRecordUncitedBadge}
            </span>
          </div>
          <h2>{locationText(item.provenance)}</h2>
        </div>

        <div className="source-actions">
          {parsed && (
            <button
              type="button"
              className="ghost-button"
              onClick={() => setShowRaw((raw) => !raw)}
            >
              {showRaw ? t.sqlFormattedView : t.sqlRawView}
            </button>
          )}
          <button
            type="button"
            className="evidence-link-btn"
            onClick={() => onOpenEvidence(item.evidence_id)}
          >
            <span>{t.sqlOpenDetails}</span>
            <ArrowUpRightIcon width={13} height={13} />
          </button>
        </div>
      </div>

      {!showRaw && parsed ? (
        <div className="sql-kv-grid">
          {Object.entries(parsed).map(([key, value]) => (
            <div className="sql-kv-cell" key={key}>
              <span>{key}</span>
              <strong dir="auto">
                {value == null ? "—" : String(value)}
              </strong>
            </div>
          ))}
        </div>
      ) : (
        <pre className="sql-raw-pre" dir="ltr">
          {parsed ? JSON.stringify(parsed, null, 2) : item.content}
        </pre>
      )}
    </article>
  );
}

export function SqlView({
  t,
  currentRun,
  onRefreshRun,
  onOpenEvidence,
}: SqlViewProps) {
  const sqlSteps =
    currentRun?.steps.filter((step) => step.stage === "text_to_sql") || [];
  const sqlEvidence =
    currentRun?.evidence.filter((item) => item.kind === "sql_record") || [];
  const supportingIds = new Set(
    currentRun?.citations.map((citation) => citation.evidence_id) || [],
  );
  const anySqlCited = sqlEvidence.some((item) =>
    supportingIds.has(item.evidence_id),
  );
  const sqlRetrievedNotSupporting =
    sqlEvidence.length > 0 &&
    currentRun?.answer_status === "insufficient" &&
    !anySqlCited;
  const latestSqlMeta = (sqlSteps[sqlSteps.length - 1]?.metadata || {}) as Record<
    string,
    unknown
  >;
  const sqlOutcome =
    typeof latestSqlMeta.sql_outcome === "string"
      ? latestSqlMeta.sql_outcome
      : sqlSteps.length
        ? sqlSteps.some((step) => step.status === "failed")
          ? "execution_failed"
          : sqlEvidence.length
            ? "executed_with_rows"
            : "executed_zero_rows"
        : "not_required";
  const validatedSql =
    typeof latestSqlMeta.validated_sql === "string"
      ? latestSqlMeta.validated_sql
      : null;

  return (
    <section className="view-page view-enter">
      <div className="view-intro">
        <div>
          <div className="welcome-kicker">
            <span className="kicker-line" />
            ELORA / {t.sql}
          </div>
          <h1>{t.sqlTitle}</h1>
          <p className="intro">{t.sqlIntro}</p>
        </div>

        <button
          type="button"
          className="secondary-button"
          onClick={onRefreshRun}
          disabled={!currentRun}
        >
          <RefreshIcon width={14} height={14} />
          <span>{t.refresh}</span>
        </button>
      </div>

      {sqlSteps.length > 0 && (
        <div
          className={`sql-summary ${
            sqlOutcome === "blocked_unsafe" ||
            sqlOutcome === "execution_failed" ||
            sqlOutcome === "source_unavailable"
              ? "sql-summary-error"
              : sqlOutcome === "executed_zero_rows" || sqlRetrievedNotSupporting
                ? "sql-summary-warn"
                : ""
          }`}
        >
          <span className="sql-lock" aria-hidden="true">
            {sqlOutcome === "blocked_unsafe" ||
            sqlOutcome === "execution_failed" ||
            sqlOutcome === "source_unavailable" ? (
              <AlertIcon width={18} height={18} />
            ) : (
              <ShieldCheckIcon width={18} height={18} />
            )}
          </span>
          <div style={{ minWidth: 0, flex: 1 }}>
            <span className="section-label">{t.sqlGatewayLabel}</span>
            <h2>
              {sqlOutcome === "executed_zero_rows"
                ? t.sqlNoRowsTitle
                : sqlRetrievedNotSupporting
                  ? t.sqlRetrievedNotSupportingTitle
                  : sqlOutcome === "source_unavailable"
                    ? t.sqlUnavailableTitle
                    : sqlOutcome === "blocked_unsafe" ||
                        sqlOutcome === "execution_failed"
                      ? t.sqlFailedTitle
                      : t.sqlVerifiedTitle}
            </h2>
            <p>
              {sqlSteps
                .map(
                  (step) =>
                    `${step.summary || step.status}${
                      step.error_code ? ` (${step.error_code})` : ""
                    }`,
                )
                .join(" · ")}
            </p>
            {validatedSql && (
              <pre className="sql-validated-box" dir="ltr">
                {validatedSql}
              </pre>
            )}
          </div>
        </div>
      )}

      {sqlEvidence.length > 0 ? (
        <div className="sql-records">
          {sqlEvidence.map((item) => (
            <SqlRecordCard
              key={item.evidence_id}
              item={item}
              cited={supportingIds.has(item.evidence_id)}
              t={t}
              onOpenEvidence={onOpenEvidence}
            />
          ))}
        </div>
      ) : (
        <div className="empty-state">
          <span className="empty-symbol">
            <SqlIcon width={22} height={22} />
          </span>
          <h2>
            {sqlOutcome === "executed_zero_rows"
              ? t.sqlNoRowsTitle
              : sqlOutcome === "source_unavailable"
                ? t.sqlUnavailableTitle
                : sqlOutcome === "blocked_unsafe" ||
                    sqlOutcome === "execution_failed"
                  ? t.sqlFailedTitle
                  : currentRun
                    ? t.sqlNotRequiredTitle
                    : t.sqlEmpty}
          </h2>
          <p>{t.sqlEmpty}</p>
        </div>
      )}
    </section>
  );
}
