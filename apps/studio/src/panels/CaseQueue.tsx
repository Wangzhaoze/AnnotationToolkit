import { useEffect, useRef } from "react";
import { Camera, CheckCheck, ChevronDown, ChevronUp, Radar, RefreshCw, Search } from "lucide-react";
import { CATEGORY_COLORS, className, classColor, issueName } from "../lib/labels";
import type { Case } from "../lib/types";
import { nextCase, openCase, reloadCases, setState, useI18n, useStudio, visibleCases } from "../store";
import { ResolveButton } from "../components/TrackActions";

function priorityColor(c: Case) {
  if (c.source === "lidar") return CATEGORY_COLORS.lidar;
  if (c.kind === "missing") return CATEGORY_COLORS.missing;
  return c.priority >= 90 ? CATEGORY_COLORS.problem : c.priority >= 70 ? "#ff7b6b" : "#ffa58f";
}

export default function CaseQueue() {
  const s = useStudio();
  const { t, lang } = useI18n();
  const list = visibleCases(s);
  const total = s.session?.sequence.total_frames ?? 1;
  const activeRef = useRef<HTMLDivElement>(null);
  const f = s.caseFilter;
  const classes = [...new Set(s.cases.map((c) => c.class_name))].sort();

  useEffect(() => { activeRef.current?.scrollIntoView({ block: "nearest" }); }, [s.activeCase?.id]);

  const setFilter = (patch: Partial<typeof f>) => {
    setState({ caseFilter: { ...f, ...patch } });
    if (patch.status || patch.source) void reloadCases();
  };
  const camera = s.cases.filter((c) => c.source === "camera").length;
  const lidar = s.cases.length - camera;

  return (
    <div className="panel">
      <div className="panel-toolbar">
        <div className="seg">
          {(["pending", "done", "all"] as const).map((k) => (
            <button key={k} className={f.status === k ? "on" : ""} onClick={() => setFilter({ status: k })}>{t(k === "pending" ? "q.pending" : k === "done" ? "q.done" : "q.all")}</button>
          ))}
        </div>
        <div className="seg">
          {(["all", "camera", "lidar"] as const).map((k) => (
            <button key={k} className={f.source === k ? "on" : ""} onClick={() => setFilter({ source: k })} title={t(k === "camera" ? "q.cameraTip" : k === "lidar" ? "q.lidarTip" : "q.allTip")}>
              {t(k === "camera" ? "q.camera" : k === "lidar" ? "q.lidar" : "q.all")}
            </button>
          ))}
        </div>
        <span className="grow" />
        <button className="btn icon sm ghost" title={t("q.prev")} onClick={() => nextCase(-1)}><ChevronUp size={14} /></button>
        <button className="btn icon sm ghost" title={t("q.next")} onClick={() => nextCase(1)}><ChevronDown size={14} /></button>
        <button className="btn icon sm ghost" title={t("common.refresh")} onClick={() => void reloadCases()}><RefreshCw size={13} /></button>
      </div>
      <div className="panel-toolbar" style={{ minHeight: 0, paddingTop: 4, paddingBottom: 6 }}>
        <div className="row grow" style={{ position: "relative" }}>
          <Search size={13} style={{ position: "absolute", left: 7, color: "var(--faint)" }} />
          <input className="input grow" style={{ paddingLeft: 24 }} placeholder={t("q.search")} value={f.search} onChange={(e) => setFilter({ search: e.target.value })} onKeyDown={(e) => e.stopPropagation()} />
        </div>
        <div className="row" style={{ flexWrap: "wrap", gap: 4, width: "100%" }}>
          {classes.map((c) => (
            <button key={c} className={`chip click ${f.classes.includes(c) ? "on" : ""}`} onClick={() => setFilter({ classes: f.classes.includes(c) ? f.classes.filter((x) => x !== c) : [...f.classes, c] })}>
              <span className="sw" style={{ background: classColor(c) }} /> {className(c, lang)}
            </button>
          ))}
        </div>
        <div className="muted" style={{ fontSize: 11, width: "100%" }}>
          {t("q.summary", { n: list.length })} · <Camera size={11} style={{ verticalAlign: -1 }} /> {camera} · <Radar size={11} style={{ verticalAlign: -1 }} /> {lidar}
          {s.overview ? <> · {t("q.decided", { n: s.overview.decided.reduce((a, b) => a + b, 0) })}</> : null}
        </div>
      </div>
      <div className="panel-body">
        {!list.length ? <div className="empty"><CheckCheck size={22} />{t("q.empty")}</div> : null}
        {list.map((c) => {
          const active = s.activeCase?.id === c.id;
          const color = priorityColor(c);
          const range = `${c.first + 1}${c.last !== c.first ? `–${c.last + 1}` : ""}`;
          return (
            <div key={c.id} ref={active ? activeRef : undefined} role="button" tabIndex={0} className={`list-item ${active ? "active" : ""} ${c.status === "done" ? "resolved" : ""}`}
              onClick={() => void openCase(c)} onKeyDown={(e) => { if (e.key === "Enter") { e.stopPropagation(); void openCase(c); } }}>
              <span className="prio" style={{ background: color }} />
              <div className="title">
                {c.source === "lidar" ? <Radar size={12} color={CATEGORY_COLORS.lidar} /> : <Camera size={12} color={color} />}
                <span className="mono ellipsis">{c.track_id ?? c.group_id}</span>
                <span className="chip"><span className="sw" style={{ background: classColor(c.class_name) }} />{className(c.class_name, lang)}</span>
                <span className="grow" />
                {c.status === "done" ? <span className="edit-mark resolved"><CheckCheck size={12} /> {t("act.caseDone")}</span> : active ? (
                  <ResolveButton ready={s.doneReady === c.id} />
                ) : <span className="faint mono" style={{ fontSize: 11 }}>{c.priority}</span>}
              </div>
              <div className="meta">
                {Object.entries(c.types).map(([type, n]) => (
                  <span key={type} className="tag" style={{ background: color + "1f", color }}>{issueName(type, lang)}{n > 1 ? ` ×${n}` : ""}</span>
                ))}
                {c.merge_into ? <span className="faint">→ {c.merge_into}</span> : null}
              </div>
              <div className="meta muted mono" style={{ fontSize: 11 }}>
                {t("q.frames", { range })} · {c.source === "lidar" ? t("q.nFrames", { n: c.frames.length }) : t("q.pendingOf", { a: c.pending, b: c.issues })}
                {c.track_category === "problem" ? <span className="tag" style={{ background: "#ff5d5d22", color: "#ff5d5d" }}>{t("q.problemTrack")}</span> : null}
                {c.kind === "missing" && (c.hits ?? 0) >= 3 ? <span className="tag" style={{ background: "#ff9f1c22", color: "#ff9f1c" }}>{t("q.repeated")}</span> : null}
              </div>
              <div className="minibar">
                <span style={{ left: `${(c.first / total) * 100}%`, width: `max(2px, ${((c.last - c.first + 1) / total) * 100}%)`, background: color }} />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
