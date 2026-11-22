import { useEffect, useMemo, useState } from "react";
import { DockviewReact, type DockviewApi, type DockviewReadyEvent, type IDockviewPanelHeaderProps, type IDockviewPanelProps } from "dockview-react";
import {
  AlertTriangle, AppWindow, Box, Check, ChevronDown, ChevronLeft, ChevronRight, CircleSlash, Command, Keyboard, Languages, LayoutDashboard, ListChecks, Loader2,
  Moon, Redo2, Save, Sun, Undo2, X,
} from "lucide-react";
import CommandPalette from "./CommandPalette";
import ErrorBoundary from "./ErrorBoundary";
import ProjectSetup from "./components/ProjectSetup";
import { LAYOUT_KEY, PANELS, applyPreset, isPreset, openPanel } from "./layout";
import { SHORTCUTS, installShortcuts } from "./shortcuts";
import { className, issueName } from "./lib/labels";
import { closeCase, init, nextCase, pendingCount, redoAction, saveDrafts, setView, toast, undoAction, useI18n, useStudio, visibleCases } from "./store";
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
  const [openIds, setOpenIds] = useState<string[]>([]);

  useEffect(() => { void init(); }, []);
  useEffect(() => installShortcuts(() => setPalette(true), () => setHelp(true)), []); // returns the cleanup
  useEffect(() => { document.documentElement.dataset.theme = s.view.theme; }, [s.view.theme]);
  useEffect(() => { document.documentElement.lang = lang === "zh" ? "zh-CN" : "en"; }, [lang]);
  useEffect(() => { document.title = WINDOW_NAME === "main" ? "Annotation Studio" : `Annotation Studio · ${WINDOW_NAME}`; }, []);
  // Opening a case also brings the track panel forward, unless that would hide the queue or the inspector.
  useEffect(() => {
    const tracks = api?.getPanel("tracks");
    if (!api || !tracks || !s.activeCase) return;
    const shared = ["cases", "inspector"].some((id) => api.getPanel(id)?.group.id === tracks.group.id);
    if (!shared) tracks.api.setActive();
  }, [api, s.activeCase?.id]); // eslint-disable-line react-hooks/exhaustive-deps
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
  const cases = visibleCases(s);
  const caseIndex = s.activeCase ? cases.findIndex((c) => c.id === s.activeCase!.id) : -1;
  const pendingCases = s.cases.filter((c) => c.status === "pending").length;
  const rail = useMemo(() => ["cases", "tracks", "history", "automation", "viewport", "bev", "camera", "editor", "inspector", "radar"], []);

  if (s.status === "error") {
    if (s.needsProject) {
      return (
        <div className="loading-screen">
          <div className="sheet">
            <h3>{t("setup.title")}</h3>
            <p className="muted" style={{ marginTop: 0 }}>{t("app.noSequence")}</p>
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
        <div className="crumb click" role="button" tabIndex={0} title={t("setup.open")} onClick={() => setSetup(true)}>
          {s.session ? (
            <>
              <span>RaDelft</span><ChevronRight size={12} /><b>{s.session.sequence.name}</b><ChevronRight size={12} />
              <span className="mono" title={t("top.writeLayer")}>{s.session.layers.active}</span>
            </>
          ) : <span className="row"><Loader2 size={13} className="spin" /> {t("app.loadingSeq")}</span>}
        </div>
        <span className="spacer" />
        {s.activeCase ? (
          <div className="row" style={{ gap: 4 }}>
            <button className="btn icon sm ghost" onClick={() => nextCase(-1)} title={t("top.prevCase")}><ChevronLeft size={15} /></button>
            <span className="chip" style={{ maxWidth: 380 }}>
              <span className="mono">{caseIndex + 1}/{cases.length}</span>
              <b className="ellipsis" style={{ color: "var(--text)" }}>{s.activeCase.track_id ?? s.activeCase.group_id}</b>
              <span className="ellipsis">{className(s.activeCase.class_name, lang)} · {Object.keys(s.activeCase.types).map((x) => issueName(x, lang)).join(" / ")}</span>
            </span>
            <button className="btn icon sm ghost" onClick={() => nextCase(1)} title={t("top.nextCase")}><ChevronRight size={15} /></button>
            <button className={`btn sm ok ${s.doneReady === s.activeCase.id ? "ready" : ""}`} disabled={s.activeCase.status === "done"} onClick={() => void closeCase("resolved")} title={t("top.resolveTip")}><Check size={13} /> {t("top.resolved")}</button>
            <button className="btn sm" onClick={() => void closeCase("ignored")} title={t("top.ignoreTip")}><CircleSlash size={13} /> {t("top.ignore")}</button>
          </div>
        ) : pendingCases ? (
          <button className="btn sm" onClick={() => nextCase(1)}><ListChecks size={13} /> {t("top.startReview", { n: pendingCases })}</button>
        ) : null}
        <span className="spacer" />
        <button className={`btn sm ${changes ? "primary" : ""}`} disabled={!changes} onClick={() => void saveDrafts()} title={t("top.saveTip")}>
          <Save size={13} /> {changes ? t("top.saveN", { n: changes }) : t("top.saved")}
        </button>
        <button className="btn icon sm ghost" onClick={() => void undoAction()} title={t("top.undo")}><Undo2 size={14} /></button>
        <button className="btn icon sm ghost" onClick={() => void redoAction()} disabled={!s.redoStack.length} title={t("top.redo")}><Redo2 size={14} /></button>
        <div style={{ position: "relative" }}>
          <button className="btn sm ghost" onClick={() => setLayoutMenu(!layoutMenu)}><LayoutDashboard size={14} /> {t("top.layout")} <ChevronDown size={12} /></button>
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
          <button className={`btn sm ghost ${s.peers.length ? "peers" : ""}`} onClick={() => setWindowMenu(!windowMenu)} title={t("win.tip")}>
            <AppWindow size={14} /> {s.peers.length ? t("win.synced", { n: s.peers.length + 1 }) : t("win.title")} <ChevronDown size={12} />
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
              <div className="menu-note">{t("win.note", { name: WINDOW_NAME })}</div>
            </div>
          ) : null}
        </div>
        <button className="btn icon sm ghost" onClick={() => setView({ theme: s.view.theme === "dark" ? "light" : "dark" })} title={t("top.theme")}>{s.view.theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}</button>
        <button className="btn sm ghost lang-toggle" onClick={() => setView({ lang: lang === "zh" ? "en" : "zh" })} title={`${t("top.language")} (Ctrl+L)`}>
          <Languages size={14} /> <span className={lang === "zh" ? "on" : ""}>中</span><span className="faint">/</span><span className={lang === "en" ? "on" : ""}>EN</span>
        </button>
        <button className="btn sm ghost" onClick={() => setPalette(true)} title={t("top.palette")}><Command size={13} /> <span className="kbd">Ctrl K</span></button>
        <button className="btn icon sm ghost" onClick={() => setHelp(true)} title={t("top.shortcuts")}><Keyboard size={14} /></button>
      </header>

      <nav className="rail">
        {rail.map((id, i) => {
          const def = PANELS[id];
          return (
            <div key={id} style={{ display: "contents" }}>
              {i === 4 ? <div className="sep" /> : null}
              <button className={`rail-btn ${openIds.includes(id) ? "active" : ""}`} title={t(def.title)} onClick={() => openPanel(api, id)}>
                <def.icon size={16} />
                {id === "cases" && pendingCases ? <span className="badge">{pendingCases > 99 ? "99+" : pendingCases}</span> : null}
              </button>
            </div>
          );
        })}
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
        {s.session?.review ? <span>{t("status.review", { run: s.session.review.run_id })}</span> : null}
        <span>{t("status.pending", { n: pendingCases })}</span>
        <span>{t("status.autosave")} <button className="btn sm ghost" style={{ height: 18 }} onClick={() => setView({ autoSave: !s.view.autoSave })}>{s.view.autoSave ? t("common.on") : t("common.off")}</button></span>
      </footer>

      {palette ? <CommandPalette api={api} onClose={() => setPalette(false)} onHelp={() => setHelp(true)} /> : null}
      {setup ? (
        <div className="modal-backdrop" onClick={() => setSetup(false)}>
          <div className="sheet" onClick={(e) => e.stopPropagation()}>
            <h3>{t("setup.title")}</h3>
            <ProjectSetup onDone={() => setSetup(false)} />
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
