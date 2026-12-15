const navigation = [
  { label: "Overview", active: true },
  { label: "Sources", active: false },
  { label: "Ask ATLAS", active: false },
  { label: "Knowledge graph", active: false },
];

export function WorkspaceShell() {
  return (
    <main className="workspace-shell">
      <aside className="sidebar" aria-label="Workspace navigation">
        <a className="brand" href="#home" aria-label="ATLAS RAG home">
          <span className="brand-mark" aria-hidden="true">A</span>
          <span className="brand-copy"><strong>ATLAS</strong><small>KNOWLEDGE WORKSPACE</small></span>
        </a>
        <div className="workspace-label">WORKSPACE</div>
        <nav className="nav-list" aria-label="Main navigation">
          {navigation.map((item) => (
            <div
              key={item.label}
              className={`nav-item${item.active ? " nav-item-active" : " nav-item-pending"}`}
              aria-current={item.active ? "page" : undefined}
              aria-disabled={!item.active}
            >
              <span className="nav-dot" aria-hidden="true" />
              {item.label}
              {!item.active && <span className="nav-pending">Soon</span>}
            </div>
          ))}
        </nav>
        <div className="sidebar-footer">
          <span className="footer-orb" aria-hidden="true" />
          <div><strong>ATLAS RAG</strong><small>Local-first by design</small></div>
        </div>
      </aside>

      <section className="main-panel" id="home">
        <header className="topbar">
          <div className="breadcrumbs"><span>Workspace</span><span className="crumb-separator">/</span><strong>Overview</strong></div>
          <div className="topbar-meta"><span className="environment-tag"><span />Foundation setup</span><span className="avatar" aria-label="Single-user workspace">A</span></div>
        </header>

        <div className="content">
          <div className="welcome-kicker"><span className="kicker-line" /> YOUR KNOWLEDGE, IN CONTEXT</div>
          <h1>A clearer view of<br /><em>what you know.</em></h1>
          <p className="intro">ATLAS brings documents and structured data into one evidence-grounded workspace. The foundation is ready; source and query workflows will arrive in their implementation milestones.</p>

          <div className="foundation-card">
            <div className="card-icon" aria-hidden="true"><span /><span /><span /></div>
            <div className="card-copy">
              <div className="card-label">WORKSPACE FOUNDATION</div>
              <h2>Built to connect the dots.</h2>
              <p>Designed for Arabic and English knowledge across documents, spreadsheets, and PostgreSQL sources.</p>
            </div>
            <div className="card-index" aria-hidden="true">01</div>
          </div>

          <footer className="content-footer"><span>ATLAS RAG</span><span>Evidence first. Always.</span></footer>
        </div>
      </section>
    </main>
  );
}
