"use client";

import { useEffect, useState } from "react";

import { CheckIcon, CloseIcon, CopyIcon } from "@/components/ui/icons";
import { type CopyDictionary, locationText } from "@/lib/locale";
import type { EvidenceDetail } from "@/lib/types";

type EvidenceDrawerProps = {
  evidence: EvidenceDetail | null;
  loading: boolean;
  t: CopyDictionary;
  onClose: () => void;
};

export function EvidenceDrawer({
  evidence,
  loading,
  t,
  onClose,
}: EvidenceDrawerProps) {
  const [copiedId, setCopiedId] = useState(false);

  useEffect(() => {
    setCopiedId(false);
  }, [evidence?.evidence_id]);

  useEffect(() => {
    if (!evidence && !loading) return;
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") onClose();
    }
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [evidence, loading, onClose]);

  if (!evidence && !loading) return null;

  async function copyEvidenceId() {
    if (!evidence) return;
    try {
      await navigator.clipboard.writeText(evidence.evidence_id);
      setCopiedId(true);
      window.setTimeout(() => setCopiedId(false), 1800);
    } catch {
      /* clipboard permission optional */
    }
  }

  return (
    <>
      <div className="drawer-backdrop" aria-hidden="true" onClick={onClose} />
      <aside
        className="evidence-drawer"
        role="dialog"
        aria-modal="true"
        aria-label={t.details}
      >
        <div className="drawer-header">
          <div>
            <span className="section-label">{t.details}</span>
            <h2>
              {evidence
                ? evidence.kind.replaceAll("_", " ")
                : t.loadingEvidence}
            </h2>
          </div>
          <button
            type="button"
            className="ghost-button"
            onClick={onClose}
            aria-label={t.close}
          >
            <CloseIcon width={16} height={16} />
            <span>{t.close}</span>
          </button>
        </div>

        <div className="drawer-body">
          {loading && !evidence ? (
            <div className="skeleton-grid">
              <div className="skeleton-line skeleton-line-lg" />
              <div className="skeleton-line" />
              <div className="skeleton-line skeleton-line-md" />
              <div className="skeleton-line skeleton-line-sm" />
            </div>
          ) : evidence ? (
            <>
              <div className="drawer-content-box" dir="auto">
                {evidence.content}
              </div>

              <dl className="drawer-meta-list">
                <div>
                  <dt>{t.evidenceIdLabel}</dt>
                  <dd>
                    <button
                      type="button"
                      className="trace-badge"
                      onClick={() => void copyEvidenceId()}
                    >
                      <span>{evidence.evidence_id}</span>
                      {copiedId ? (
                        <CheckIcon width={13} height={13} />
                      ) : (
                        <CopyIcon width={13} height={13} />
                      )}
                    </button>
                  </dd>
                </div>
                <div>
                  <dt>{t.sourceLabel}</dt>
                  <dd>{evidence.source_name || evidence.source_id}</dd>
                </div>
                {evidence.document_name && (
                  <div>
                    <dt>{t.documentLabel}</dt>
                    <dd>{evidence.document_name}</dd>
                  </div>
                )}
                <div>
                  <dt>{t.locationLabel}</dt>
                  <dd>{locationText(evidence.provenance)}</dd>
                </div>
                <div>
                  <dt>{t.channelLabel}</dt>
                  <dd>{evidence.channel || evidence.kind}</dd>
                </div>
                {evidence.score != null && (
                  <div>
                    <dt>{t.scoreLabel}</dt>
                    <dd>{evidence.score.toFixed(4)}</dd>
                  </div>
                )}
                {evidence.language && (
                  <div>
                    <dt>{t.languageLabel}</dt>
                    <dd>{evidence.language.toUpperCase()}</dd>
                  </div>
                )}
              </dl>
            </>
          ) : null}
        </div>
      </aside>
    </>
  );
}
