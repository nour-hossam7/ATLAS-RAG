"use client";

import { ChangeEvent, DragEvent, useMemo, useState } from "react";

import {
  FileTextIcon,
  RefreshIcon,
  SearchIcon,
  SourcesIcon,
  SpreadsheetIcon,
  SqlIcon,
  UploadIcon,
} from "@/components/ui/icons";
import { type CopyDictionary, statusLabel } from "@/lib/locale";
import type { Source, Workspace } from "@/lib/types";

type SourceFilter = "all" | "pdf" | "excel" | "postgresql";

type SourcesViewProps = {
  t: CopyDictionary;
  workspace: Workspace | null;
  sources: Source[];
  uploading: boolean;
  connectingSql: boolean;
  inspectingSourceId: string | null;
  onUploadFiles: (files: File[]) => void;
  onConnectSql: () => void;
  onInspectSql: (sourceId: string) => void;
  onRefresh: () => void;
};

export function SourcesView({
  t,
  workspace,
  sources,
  uploading,
  connectingSql,
  inspectingSourceId,
  onUploadFiles,
  onConnectSql,
  onInspectSql,
  onRefresh,
}: SourcesViewProps) {
  const [filter, setFilter] = useState<SourceFilter>("all");
  const [search, setSearch] = useState("");
  const [dragActive, setDragActive] = useState(false);

  const filteredSources = useMemo(() => {
    const query = search.trim().toLowerCase();
    return sources.filter((source) => {
      if (filter !== "all" && source.source_type !== filter) return false;
      if (query && !source.name.toLowerCase().includes(query)) return false;
      return true;
    });
  }, [sources, filter, search]);

  function handleFileInput(event: ChangeEvent<HTMLInputElement>) {
    if (!event.target.files?.length) return;
    onUploadFiles(Array.from(event.target.files));
    event.target.value = "";
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragActive(false);
    if (uploading || !workspace) return;
    const files = Array.from(event.dataTransfer.files).filter((file) => {
      const lower = file.name.toLowerCase();
      return lower.endsWith(".pdf") || lower.endsWith(".xlsx");
    });
    if (files.length) onUploadFiles(files);
  }

  function sourceTypeSubtitle(sourceType: string) {
    if (sourceType === "pdf") return t.pdfTypeLabel;
    if (sourceType === "excel") return t.excelTypeLabel;
    return t.sqlTypeLabel;
  }

  function renderTypeIcon(sourceType: string) {
    if (sourceType === "pdf") return <FileTextIcon width={14} height={14} />;
    if (sourceType === "excel") return <SpreadsheetIcon width={14} height={14} />;
    return <SqlIcon width={14} height={14} />;
  }

  return (
    <section className="view-page view-enter">
      <div className="view-intro">
        <div>
          <div className="welcome-kicker">
            <span className="kicker-line" />
            ELORA / {t.sources}
          </div>
          <h1>{t.sourceManager}</h1>
          <p className="intro">{t.sourcesIntro}</p>
        </div>

        <div className="source-actions">
          <button
            type="button"
            className="secondary-button"
            disabled={connectingSql || !workspace}
            onClick={onConnectSql}
          >
            <SqlIcon width={15} height={15} />
            <span>{connectingSql ? t.connectingSql : t.connectSql}</span>
          </button>

          <label
            className={`primary-button upload-button ${
              uploading || !workspace ? "upload-disabled" : ""
            }`}
          >
            {uploading ? (
              <span className="button-spinner" />
            ) : (
              <UploadIcon width={15} height={15} />
            )}
            <span>{uploading ? t.uploading : t.upload}</span>
            <input
              type="file"
              accept=".pdf,.xlsx,application/pdf,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
              multiple
              disabled={uploading || !workspace}
              onChange={handleFileInput}
            />
          </label>
        </div>
      </div>

      <div
        className={`sources-dropzone ${
          dragActive ? "sources-dropzone-active" : ""
        }`}
        onDragOver={(event) => {
          event.preventDefault();
          if (!uploading && workspace) setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={handleDrop}
      >
        <div className="dropzone-copy">
          <span className="dropzone-icon">
            <UploadIcon width={20} height={20} />
          </span>
          <div>
            <strong>{t.dropTitle}</strong>
            <small>{t.dropSubtitle}</small>
          </div>
        </div>
        <label
          className={`secondary-button upload-button ${
            uploading || !workspace ? "upload-disabled" : ""
          }`}
        >
          <span>{uploading ? t.uploading : t.upload}</span>
          <input
            type="file"
            accept=".pdf,.xlsx,application/pdf,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            multiple
            disabled={uploading || !workspace}
            onChange={handleFileInput}
          />
        </label>
      </div>

      <div className="source-toolbar">
        <div className="filter-pills" role="group" aria-label="Filter sources">
          {(
            [
              ["all", t.filterAll],
              ["pdf", t.filterPdf],
              ["excel", t.filterExcel],
              ["postgresql", t.filterSql],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              className={`filter-pill ${
                filter === key ? "filter-pill-active" : ""
              }`}
              onClick={() => setFilter(key)}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="source-toolbar-right">
          <div className="search-input-wrap">
            <SearchIcon width={15} height={15} className="search-input-icon" />
            <input
              type="search"
              className="search-input"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder={t.searchSources}
              aria-label={t.searchSources}
            />
          </div>

          <button type="button" className="secondary-button" onClick={onRefresh}>
            <RefreshIcon width={14} height={14} />
            <span>{t.refresh}</span>
          </button>
        </div>
      </div>

      {filteredSources.length ? (
        <div className="source-grid">
          {filteredSources.map((source, index) => {
            const jobStatus = source.latest_job?.status || source.status;
            const inspecting = inspectingSourceId === source.id;
            return (
              <article
                className="source-card stagger-item"
                style={{ animationDelay: `${Math.min(index * 25, 160)}ms` }}
                key={source.id}
              >
                <div className="source-card-top">
                  <span className={`file-icon file-${source.source_type}`}>
                    {renderTypeIcon(source.source_type)}
                    <span>
                      {source.source_type === "postgresql"
                        ? "DB"
                        : source.source_type.toUpperCase()}
                    </span>
                  </span>

                  <span className={`job-status job-${jobStatus}`}>
                    {statusLabel(jobStatus, t)}
                  </span>
                </div>

                <h2 title={source.name}>{source.name}</h2>
                <p className="source-card-subtitle">
                  {sourceTypeSubtitle(source.source_type)}
                </p>

                {source.latest_job && (
                  <div className="progress-track">
                    <span
                      style={{
                        width: `${Math.min(100, Math.max(0, source.latest_job.progress))}%`,
                      }}
                    />
                  </div>
                )}

                <div className="source-card-footer">
                  <span>
                    {source.latest_job
                      ? `${source.latest_job.stage.replaceAll("_", " ")} · ${source.latest_job.progress}%`
                      : statusLabel(source.status, t)}
                  </span>
                  {source.source_type === "postgresql" ? (
                    <button
                      type="button"
                      className="ghost-button"
                      disabled={inspecting}
                      onClick={() => onInspectSql(source.id)}
                    >
                      {inspecting ? t.inspecting : t.inspectSchema}
                    </button>
                  ) : (
                    <code>
                      {source.latest_job?.failure_code ||
                        source.source_version?.slice(0, 12) ||
                        "—"}
                    </code>
                  )}
                </div>
              </article>
            );
          })}
        </div>
      ) : sources.length > 0 ? (
        <div className="empty-state">
          <span className="empty-symbol">
            <SearchIcon width={22} height={22} />
          </span>
          <h2>{t.noMatchingSources}</h2>
        </div>
      ) : (
        <div className="empty-state">
          <span className="empty-symbol">
            <SourcesIcon width={22} height={22} />
          </span>
          <h2>{t.noSources}</h2>
          <p>{t.dropSubtitle}</p>
        </div>
      )}
    </section>
  );
}
