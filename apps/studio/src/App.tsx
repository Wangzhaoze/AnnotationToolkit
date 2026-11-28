import { useEffect, useMemo, useState } from "react";
import { DockviewReact, type DockviewApi, type DockviewReadyEvent, type IDockviewPanelHeaderProps, type IDockviewPanelProps } from "dockview-react";
import {
  AlertTriangle, AppWindow, Box, ChevronRight, Command, Database, Eye, Keyboard, Languages, LayoutDashboard, Loader2, Moon, PenLine, Sun, Tags, X,
} from "lucide-react";
import CommandPalette from "./CommandPalette";
import ErrorBoundary from "./ErrorBoundary";
import ProjectSetup from "./components/ProjectSetup";
import AnnotationFiles from "./components/AnnotationFiles";
import { LAYOUT_KEY, PANELS, applyPreset, isPreset, openPanel } from "./layout";
import { SHORTCUTS, installShortcuts } from "./shortcuts";
import { init, pendingCount, setMode, setView, toast, useI18n, useStudio } from "./store";
import { WINDOW_NAME, WINDOW_PRESET, openWindow, sameOriginUrl } from "./sync";
import { CONFIG } from "./config";

function PanelBody({ id }: { id: string }) {
  const { t } = useI18n();
  const def = PANELS[id];
  return <ErrorBoundary name={t(def.title)}><def.component /></ErrorBoundary>;
}

const components = Object.fromEntries(Object.keys(PANELS).map((id) => [id, (_: IDockviewPanelProps) => <PanelBody id={id} />]));

function Tab(props: IDockviewPanelHeaderProps) {
  const { t } = useI18n();
  const def = PANELS[props.api.component] ?? PANELS[props.api.id];
  const Icon = def?.icon ?? Box;
  return (
    <div className="tab">
      <Icon size={13} />
      <span>{def ? t(def.title) : props.api.title}</span>
      {props.api.component !== "timeline" ? (
        <button className="close" onClick={(e) => { e.stopPropagation(); props.api.close(); }} title={t("tab.close")}><X size={11} /></button>
      ) : null}
    </div>
  );
}

export default function App() {
  const s = useStudio();
  const { t, lang } = useI18n();
  const [api, setApi] = useState<DockviewApi | null>(null);
  const [palette, setPalette] = useState(false);
  const [help, setHelp] = useState(false);
  const [layoutMenu, setLayoutMenu] = useState(false);
  const [windowMenu, setWindowMenu] = useState(false);
  const [setup, setSetup] = useState(false);
  const [annotations, setAnnotations] = useState(false);
  const [openIds, setOpenIds] = useState<string[]>([]);

  useEffect(() => { void init(); }, []);
  useEffect(() => installShortcuts(() => setPalette(true), () => setHelp(true)), []); // returns the cleanup
  useEffect(() => { document.documentElement.dataset.theme = s.view.theme; }, [s.view.theme]);
  useEffect(() => { document.documentElement.lang = lang === "zh" ? "zh-CN" : "en"; }, [lang]);
  useEffect(() => { document.title = WINDOW_NAME === "main" ? "Annotation Studio" : `Annotation Studio · ${WINDOW_NAME}`; }, []);
  // Opening an object brings a hidden track list forward: its detail unfolds there. (Re-activating
  // a shown tab re-renders it and resets its scroll, so a visible list is left alone.)
  useEffect(() => {
    const tracks = api?.getPanel("tracks");
    if (!tracks || (!s.selectedTrack && !s.activeCase)) return;
    if (!tracks.api.isVisible) tracks.api.setActive();
  }, [api, s.selectedTrack, s.activeCase?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const onUnload = (e: BeforeUnloadEvent) => {
      // Another window keeps the unsaved changes alive; warn only when this is the last one.
      if (pendingCount() && !useStudio.getState().peers.length) e.preventDefault();
    };
    window.addEventListener("beforeunload", onUnload);
    return () => window.removeEventListener("beforeunload", onUnload);
  }, []);

  const onReady = (event: DockviewReadyEvent) => {
    const dock = event.api;
    setApi(dock);
    let restored = false;
    try {
      const saved = localStorage.getItem(LAYOUT_KEY);
      if (saved) {
        dock.fromJSON(JSON.parse(saved));
        restored = dock.panels.length > 0;
      }
    } catch {
      restored = false;
    }
    if (!restored) applyPreset(dock, isPreset(WINDOW_PRESET) ? WINDOW_PRESET : "review");
    const sync = () => {
      setOpenIds(dock.panels.map((p) => p.id));
      try {
        localStorage.setItem(LAYOUT_KEY, JSON.stringify(dock.toJSON()));
      } catch {
        /* ignore */
      }
    };
    dock.onDidLayoutChange(sync);
    sync();
  };

  const changes = pendingCount(s);
  const portOf = (url: string) => { try { return new URL(url).port || "80"; } catch { return url; } };
  const otherPorts = CONFIG.peers.filter((p) => portOf(p.url) !== (location.port || "80"));
  const open = async (url: string, target: string) => {
    if (!(await openWindow(url, target))) toast(t("win.blocked"), "error");
  };
  const openProblems = s.objects.filter((o) => o.status === "open").length + s.cases.filter((c) => c.status === "pending").length;
  // Data views on top; annotation, detection & tracking, automation and editing below the line.
  const rail = useMemo(() => [["viewport", "bev", "camera", "radar"], ["tracks", "pipeline", "automation", "editor", "history"]], []);

  if (s.status === "error") {
    if (s.needsProject) {
      return (
        <div className="loading-screen">
          <div className="sheet">
            <h3>{t("data.title")}</h3>
            <ProjectSetup />
          </div>
        </div>
      );
    }
    return (
      <div className="loading-screen">
        <div className="col" style={{ alignItems: "center", maxWidth: 520, textAlign: "center" }}>
          <AlertTriangle size={26} color="var(--warn)" />
          <b>{t("app.apiError")}</b>
          <span className="muted">{s.error}</span>
          <button className="btn" onClick={() => void init()}>{t("app.retry")}</button>
        </div>
      </div>
    );
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand"><span className="brand-mark"><Box size={14} /></span> Annotation Studio</div>
        <div className="crumb click" role="button" tabIndex={0} title={t("data.title")} onClick={() => setSetup(true)}>
          {s.session ? (
            <><Database size={13} /><span>RaDelft</span><ChevronRight size={12} /><b>{s.session.sequence.name}</b></>
          ) : <span className="row"><Loader2 size={13} className="spin" /> {t("app.loadingSeq")}</span>}
        </div>
        {s.session ? (
          <div className="crumb click" role="button" tabIndex={0} title={t("ann.title")} onClick={() => setAnnotations(true)}>
            <Tags size={13} /><span className="mono ellipsis">{s.session.layers.active ?? "—"}</span>
          </div>
        ) : null}
        <span className="spacer" />
        <div className="seg mode-toggle">
          <button className={s.mode === "view" ? "on" : ""} title={`${t("mode.view")} (Ctrl+E)`} onClick={() => setMode("view")}><Eye size={14} /></button>
          <button className={s.mode === "edit" ? "on edit" : ""} title={`${t("mode.edit")} (Ctrl+E)`} onClick={() => setMode("edit")}><PenLine size={14} /></button>
        </div>
        <div style={{ position: "relative" }}>
          <button className="btn icon sm ghost" title={t("top.layout")} onClick={() => setLayoutMenu(!layoutMenu)}><LayoutDashboard size={14} /></button>
          {layoutMenu ? (
            <div className="menu" style={{ right: 0, top: 30 }} onMouseLeave={() => setLayoutMenu(false)}>
              {(["review", "edit", "multi", "dual-view", "dual-edit"] as const).map((p) => (
                <button key={p} onClick={() => { if (api) applyPreset(api, p); setLayoutMenu(false); }}>{t(`top.preset.${p}`)}</button>
              ))}
              <div className="divider" />
              {Object.entries(PANELS).map(([id, def]) => (
                <button key={id} onClick={() => { openPanel(api, id); setLayoutMenu(false); }}><def.icon size={13} /> {t(def.title)}<span className="hint">{openIds.includes(id) ? t("top.opened") : t("top.open")}</span></button>
              ))}
            </div>
          ) : null}
        </div>
        <div style={{ position: "relative" }}>
          <button className={`btn icon sm ghost ${s.peers.length ? "peers" : ""}`} onClick={() => setWindowMenu(!windowMenu)}
            title={s.peers.length ? `${t("win.title")} · ${t("win.synced", { n: s.peers.length + 1 })}` : t("win.title")}>
            <AppWindow size={14} />
          </button>
          {windowMenu ? (
            <div className="menu" style={{ right: 0, top: 30 }} onMouseLeave={() => setWindowMenu(false)}>
              {otherPorts.map((p) => (
                <button key={p.url} onClick={() => { void open(p.url, `studio-${p.url}`); setWindowMenu(false); }}>
                  {t("win.openPort", { port: portOf(p.url), name: t(isPreset(p.preset) ? `preset.${p.preset}` : "preset.review") })}
                </button>
              ))}
              {otherPorts.length ? <div className="divider" /> : null}
              <button onClick={() => { void open(sameOriginUrl("edit", "dual-edit"), "studio-edit"); setWindowMenu(false); }}>{t("win.openEdit")}</button>
              <button onClick={() => { void open(sameOriginUrl("view", "dual-view"), "studio-view"); setWindowMenu(false); }}>{t("win.openView")}</button>
            </div>
          ) : null}
        </div>
        <button className="btn icon sm ghost" onClick={() => setView({ theme: s.view.theme === "dark" ? "light" : "dark" })} title={t("top.theme")}>{s.view.theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}</button>
        <button className="btn icon sm ghost" onClick={() => setView({ lang: lang === "zh" ? "en" : "zh" })} title={`${t("top.language")} (Ctrl+L)`}><Languages size={14} /></button>
        <button className="btn icon sm ghost" onClick={() => setPalette(true)} title={t("top.palette")}><Command size={14} /></button>
        <button className="btn icon sm ghost" onClick={() => setHelp(true)} title={t("top.shortcuts")}><Keyboard size={14} /></button>
      </header>

      <nav className="rail">
        {rail.map((group, g) => (
          <div key={g} style={{ display: "contents" }}>
            {g ? <div className="sep" /> : null}
            {group.map((id) => {
              const def = PANELS[id];
              return (
                <button key={id} className={`rail-btn ${openIds.includes(id) ? "active" : ""}`} title={t(def.title)} onClick={() => openPanel(api, id)}>
                  <def.icon size={16} />
                  {id === "tracks" && openProblems ? <span className="badge">{openProblems > 99 ? "99+" : openProblems}</span> : null}
                </button>
              );
            })}
          </div>
        ))}
      </nav>

      <main className="workspace">
        {s.status === "loading" ? <div className="loading-screen"><div className="row"><Loader2 size={16} className="spin" /> {t("app.loadingIndex")}</div></div> : (
          <DockviewReact
            className="dockview-theme-studio"
            theme={{ name: "studio", className: "dockview-theme-studio", gap: 4 }}
            components={components}
            defaultTabComponent={Tab}
            onReady={onReady}
          />
        )}
      </main>

      <footer className="statusbar">
        <span><span className="dot" />API</span>
        <span className="mono">{t("status.frame", { i: s.frame + 1, n: s.session?.sequence.total_frames ?? "—" })}</span>
        <span className="mono">{t("v3d.boxes", { n: s.data.boxes.length })}</span>
        {s.selectedId ? <span className="mono">{t("status.selected", { id: s.selectedTrack ?? s.selectedId })}</span> : null}
        {changes ? <span className="warn">{t("status.unsavedN", { n: changes })}</span> : null}
        <span className="grow" />
        {s.peers.length ? <span className="peers" title={s.peers.map((p) => p.name).join(", ")}>{t("win.synced", { n: s.peers.length + 1 })} · {WINDOW_NAME}</span> : null}
        {s.session?.review?.bound ? <span>{t("status.review", { run: s.session.review.run_id })}</span> : null}
        <span>{t("status.pending", { n: openProblems })}</span>
        <span className={`mode-pill ${s.mode}`}>{t(s.mode === "edit" ? "mode.edit" : "mode.view")}</span>
        <span>{t("status.autosave")} <button className="btn sm ghost" style={{ height: 18 }} onClick={() => setView({ autoSave: !s.view.autoSave })}>{s.view.autoSave ? t("common.on") : t("common.off")}</button></span>
      </footer>

      {palette ? <CommandPalette api={api} onClose={() => setPalette(false)} onHelp={() => setHelp(true)} /> : null}
      {setup ? (
        <div className="modal-backdrop" onClick={() => setSetup(false)}>
          <div className="sheet" onClick={(e) => e.stopPropagation()}>
            <h3>{t("data.title")}</h3>
            <ProjectSetup onDone={() => setSetup(false)} />
          </div>
        </div>
      ) : null}
      {annotations ? (
        <div className="modal-backdrop" onClick={() => setAnnotations(false)}>
          <div className="sheet" onClick={(e) => e.stopPropagation()}>
            <h3>{t("ann.title")}</h3>
            <AnnotationFiles />
          </div>
        </div>
      ) : null}
      {help ? (
        <div className="modal-backdrop" onClick={() => setHelp(false)}>
          <div className="sheet" onClick={(e) => e.stopPropagation()}>
            <h3>{t("help.title")}</h3>
            <div className="shortcut-grid">
              {SHORTCUTS.map(([k, v]) => <div key={k}><span>{t(v)}</span><span className="kbd">{k}</span></div>)}
            </div>
            <p className="muted" style={{ marginBottom: 0 }}>{t("help.mouse")}</p>
          </div>
        </div>
      ) : null}
      <Toasts />
    </div>
  );
}

function Toasts() {
  const toasts = useStudio((s) => s.toasts);
  return (
    <div className="toasts">
      {toasts.map((x) => (
        <div key={x.id} className={`toast ${x.kind}`}>
          <span className="grow">{x.text}</span>
          {x.action ? <button className="btn sm" onClick={x.action.run}>{x.action.label}</button> : null}
        </div>
      ))}
    </div>
  );
}
