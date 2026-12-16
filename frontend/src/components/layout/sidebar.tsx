"use client";

import { useEffect, useRef, useState } from "react";

import {
  AskIcon,
  CheckIcon,
  ChevronDownIcon,
  CloseIcon,
  GraphIcon,
  PlusIcon,
  SourcesIcon,
  SqlIcon,
} from "@/components/ui/icons";
import { type CopyDictionary, formatShortTime, statusLabel } from "@/lib/locale";
import type { Locale, QueryRun, View, Workspace } from "@/lib/types";

type SidebarProps = {
  locale: Locale;
  t: CopyDictionary;
  view: View;
  onChangeView: (view: View) => void;
  workspaces: Workspace[];
  activeWorkspace: Workspace | null;
  onSelectWorkspace: (workspace: Workspace) => void;
  onOpenCreateWorkspace: () => void;
  sourcesCount: number;
  runs: QueryRun[];
  currentRunId: string | null;
  loading: boolean;
  onSelectRun: (run: QueryRun) => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
};

const NAV_ITEMS: Array<{ key: View; icon: typeof AskIcon }> = [
  { key: "ask", icon: AskIcon },
  { key: "sources", icon: SourcesIcon },
  { key: "graph", icon: GraphIcon },
  { key: "sql", icon: SqlIcon },
];

export function Sidebar({
  locale,
  t,
  view,
  onChangeView,
  workspaces,
  activeWorkspace,
  onSelectWorkspace,
  onOpenCreateWorkspace,
  sourcesCount,
  runs,
  currentRunId,
  loading,
  onSelectRun,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  const [switcherOpen, setSwitcherOpen] = useState(false);
  const switcherRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!switcherOpen) return;
    function handleOutside(event: MouseEvent) {
      if (
        switcherRef.current &&
        !switcherRef.current.contains(event.target as Node)
      ) {
        setSwitcherOpen(false);
      }
    }
    function handleEscape(event: KeyboardEvent) {
      if (event.key === "Escape") setSwitcherOpen(false);
    }
    document.addEventListener("mousedown", handleOutside);
    document.addEventListener("keydown", handleEscape);
    return () => {
      document.removeEventListener("mousedown", handleOutside);
      document.removeEventListener("keydown", handleEscape);
    };
  }, [switcherOpen]);

  return (
    <>
      {mobileOpen && (
        <div
          className="sidebar-backdrop"
          aria-hidden="true"
          onClick={onCloseMobile}
        />
      )}
      <aside
        className={`sidebar ${mobileOpen ? "sidebar-open" : ""}`}
        aria-label={t.workspace}
      >
        <div className="sidebar-top-row">
          <a
            className="brand"
            href="#home"
            aria-label="ELORA home"
            onClick={(e) => {
              e.preventDefault();
              onChangeView("ask");
              onCloseMobile();
            }}
          >
            <span className="brand-mark" aria-hidden="true">
              E
            </span>
            <span className="brand-copy">
              <strong>{t.brandName}</strong>
              <small>{t.brandSubtitle}</small>
            </span>
          </a>
          <button
            type="button"
            className="sidebar-close-btn"
            onClick={onCloseMobile}
            aria-label={t.closeMenu}
          >
            <CloseIcon width={16} height={16} />
          </button>
        </div>

        <div className="workspace-switcher-wrap" ref={switcherRef}>
          <button
            type="button"
            className="workspace-switcher-btn"
            aria-expanded={switcherOpen}
            aria-haspopup="listbox"
            aria-label={t.switchWorkspace}
            onClick={() => setSwitcherOpen((open) => !open)}
          >
            <span className="workspace-switcher-info">
              <span className="workspace-label">{t.workspace}</span>
              <strong>{activeWorkspace?.name || "ELORA"}</strong>
              <small>
                {sourcesCount} {t.sourcesCountLabel}
              </small>
            </span>
            <ChevronDownIcon
              width={16}
              height={16}
              className={`workspace-chevron ${
                switcherOpen ? "workspace-chevron-open" : ""
              }`}
            />
          </button>

          {switcherOpen && (
            <div className="workspace-popover" role="listbox" aria-label={t.switchWorkspace}>
              <div className="workspace-option-list">
                {workspaces.map((ws) => {
                  const selected = ws.id === activeWorkspace?.id;
                  return (
                    <button
                      key={ws.id}
                      type="button"
                      role="option"
                      aria-selected={selected}
                      className={`workspace-option ${
                        selected ? "workspace-option-active" : ""
                      }`}
                      onClick={() => {
                        setSwitcherOpen(false);
                        if (!selected) onSelectWorkspace(ws);
                        onCloseMobile();
                      }}
                    >
                      <span className="workspace-option-meta">
                        <span>{ws.name}</span>
                        <small>{ws.slug}</small>
                      </span>
                      {selected && <CheckIcon width={14} height={14} />}
                    </button>
                  );
                })}
              </div>
              <button
                type="button"
                className="workspace-create-trigger"
                onClick={() => {
                  setSwitcherOpen(false);
                  onOpenCreateWorkspace();
                }}
              >
                <PlusIcon width={14} height={14} />
                {t.createWorkspace}
              </button>
            </div>
          )}
        </div>

        <nav className="nav-list" aria-label="Main navigation">
          {NAV_ITEMS.map(({ key, icon: Icon }) => {
            const active = view === key;
            return (
              <button
                key={key}
                type="button"
                onClick={() => {
                  onChangeView(key);
                  onCloseMobile();
                }}
                className={`nav-item ${active ? "nav-item-active" : ""}`}
                aria-current={active ? "page" : undefined}
              >
                <span className="nav-item-icon">
                  <Icon width={17} height={17} />
                </span>
                <span>{t[key]}</span>
                {key === "sources" && sourcesCount > 0 && (
                  <span className="nav-count-badge">{sourcesCount}</span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-section-title">{t.history}</div>
        <div className="run-history">
          {runs.slice(0, 12).map((run) => {
            const runStatus = run.answer_status || run.status;
            const selected = currentRunId === run.run_id;
            return (
              <button
                key={run.run_id}
                type="button"
                className={`history-item ${selected ? "history-selected" : ""}`}
                onClick={() => {
                  onSelectRun(run);
                  onCloseMobile();
                }}
              >
                <span className="history-item-title" dir="auto">
                  {run.question}
                </span>
                <span className="history-item-meta">
                  <span className={`history-dot history-dot-${runStatus}`} />
                  <span>{statusLabel(runStatus, t)}</span>
                  {run.created_at && (
                    <span>· {formatShortTime(run.created_at, locale)}</span>
                  )}
                </span>
              </button>
            );
          })}
          {!runs.length && !loading && (
            <p className="sidebar-empty">{t.noHistory}</p>
          )}
        </div>

        <div className="sidebar-footer">
          <span className="footer-orb" aria-hidden="true" />
          <div>
            <strong>ELORA</strong>
            <small>{t.local}</small>
          </div>
        </div>
      </aside>
    </>
  );
}
