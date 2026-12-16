"use client";

import { MenuIcon } from "@/components/ui/icons";
import type { CopyDictionary } from "@/lib/locale";
import type { HealthState, Locale, View, Workspace } from "@/lib/types";

type TopbarProps = {
  locale: Locale;
  t: CopyDictionary;
  view: View;
  workspace: Workspace | null;
  health: HealthState;
  onToggleLocale: () => void;
  onOpenMobileMenu: () => void;
};

export function Topbar({
  locale,
  t,
  view,
  workspace,
  health,
  onToggleLocale,
  onOpenMobileMenu,
}: TopbarProps) {
  const healthLabel =
    health === "healthy"
      ? t.apiHealthy
      : health === "degraded"
        ? t.apiDegraded
        : t.apiChecking;

  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          type="button"
          className="mobile-menu-btn"
          onClick={onOpenMobileMenu}
          aria-label={t.openMenu}
        >
          <MenuIcon width={18} height={18} />
        </button>
        <div className="breadcrumbs">
          <span>{workspace?.name || t.workspace}</span>
          <span className="crumb-separator" aria-hidden="true">
            /
          </span>
          <strong>{t[view]}</strong>
        </div>
      </div>

      <div className="topbar-meta">
        <span className="health-pill" title={healthLabel}>
          <span className={`health-dot health-dot-${health}`} aria-hidden="true" />
          <span className="health-pill-text">{healthLabel}</span>
        </span>

        <button
          type="button"
          className="locale-toggle"
          onClick={onToggleLocale}
          aria-label={
            locale === "en" ? "Switch language to Arabic" : "Switch language to English"
          }
        >
          {t.locale}
        </button>

        <span className="avatar" aria-label={t.local} title={t.local}>
          E
        </span>
      </div>
    </header>
  );
}
