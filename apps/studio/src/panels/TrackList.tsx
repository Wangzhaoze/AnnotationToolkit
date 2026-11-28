import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Anchor, Check, CheckCheck, ChevronDown, ChevronUp, CircleHelp, CircleSlash, EyeOff, Navigation, Plus, Search, X } from "lucide-react";
import { CATEGORY_COLORS, className, classColor, issueName } from "../lib/labels";
import type { Case, Motion, TrackObject } from "../lib/types";
import { addNewObject, decideObject, deleteTrack, openCase, openObject, useI18n, useStudio } from "../store";
import ObjectDetail from "./TrackDetail";

const ROW = 50;
type Status = "all" | "open" | "resolved" | "clean";
type Row = { kind: "track"; o: TrackObject } | { kind: "missing"; c: Case };
/** Camera-seen objects without a box are listed under this problem type. */
const MISSED = "missing_3d_candidate";

export function MotionIcon({ motion, size = 12 }: { motion: Motion | "missing"; size?: number }) {
  const { t } = useI18n();
  if (motion === "static") return <Anchor size={size} className="motion static" aria-label={t("motion.static")} />;
  if (motion === "moving") return <Navigation size={size} className="motion moving" aria-label={t("motion.moving")} />;
  if (motion === "missing") return <EyeOff size={size} className="motion missing" aria-label={t("tl.missedObject")} />;
  return <CircleHelp size={size} className="motion uncertain" aria-label={t("motion.uncertain")} />;
}

function readFilters() {
  try {
    return JSON.parse(localStorage.getItem("studio.trackFilters") || "{}");
  } catch {
    return {};
  }
}

/** The open item's detail under its row; reports how much taller the row got so the rows below move down. */
function Expanded({ onHeight }: { onHeight: (h: number) => void }) {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const row = ref.current?.parentElement;
    if (!row) return;
    const measure = () => onHeight(Math.max(0, row.offsetHeight - ROW));
    const ro = new ResizeObserver(measure);
    ro.observe(row);
    measure();
    return () => {
      ro.disconnect();
      onHeight(0);
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  return <div ref={ref} onClick={(e) => e.stopPropagation()}><ObjectDetail /></div>;
}

/**
 * Every track (and every camera-seen object without a box), filterable by problem, motion and
 * class. The open object unfolds under its row with its detail; problem rows carry Done /
 * Ignore, every track Delete.
 */
export default function TrackList() {
  const s = useStudio();
  const { t, lang } = useI18n();
  const saved = useMemo(readFilters, []);
  const [query, setQuery] = useState<string>(saved.query ?? "");
  const [status, setStatus] = useState<Status>(saved.status ?? "all");
  const [motion, setMotion] = useState<"all" | Motion>(saved.motion ?? "all");
  const [classes, setClasses] = useState<string[]>(saved.classes ?? []);
  const [types, setTypes] = useState<string[]>(saved.types ?? []);
  const [sort, setSort] = useState<"priority" | "id" | "first">(saved.sort ?? "priority");
  const [scroll, setScroll] = useState(0);
  const [height, setHeight] = useState(400);
  const [folded, setFolded] = useState<string | null>(null);
  const [extra, setExtra] = useState(0);
  const [confirm, setConfirm] = useState<string | null>(null);
  const body = useRef<HTMLDivElement>(null);
  useEffect(() => {
    try {
      localStorage.setItem("studio.trackFilters", JSON.stringify({ query, status, motion, classes, types, sort }));
    } catch {
      /* storage unavailable */
    }
  }, [query, status, motion, classes, types, sort]);

  // Problem types present, with how many objects carry each.
  const typeCounts = useMemo(() => {
    const out = new Map<string, number>();
    for (const o of s.objects) for (const k of Object.keys(o.open)) out.set(k, (out.get(k) ?? 0) + 1);
    const missed = s.cases.filter((c) => c.status === "pending").length;
    if (missed) out.set(MISSED, (out.get(MISSED) ?? 0) + missed);
    return [...out.entries()].sort((a, b) => b[1] - a[1]);
  }, [s.objects, s.cases]);
  const allClasses = useMemo(() => [...new Set(s.objects.map((o) => o.class_name))].sort(), [s.objects]);

  const rows = useMemo<Row[]>(() => {
    const q = query.trim().toLowerCase();
    const keep = (o: TrackObject) => {
      if (o.track_id === s.selectedTrack) return true;
      if (q && !o.track_id.toLowerCase().includes(q) && !o.class_name.includes(q)) return false;
      if (status !== "all" && o.status !== status) return false;
      if (motion !== "all" && o.motion !== motion) return false;
      if (classes.length && !classes.includes(o.class_name)) return false;
      if (types.length && !types.some((k) => o.open[k])) return false;
      return true;
    };
    const tracks: Row[] = s.objects.filter(keep).map((o) => ({ kind: "track", o }));
    const missing: Row[] = s.cases
      .filter((c) => c.id === s.activeCase?.id || ((status === "all" || (status === "open" ? c.status === "pending" : status === "resolved" && c.status === "done"))
        && motion === "all" && (!classes.length || classes.includes(c.class_name)) && (!types.length || types.includes(MISSED))
        && (!q || `${c.group_id ?? ""} ${c.class_name}`.toLowerCase().includes(q))))
      .map((c) => ({ kind: "missing", c }));
    const all = [...missing, ...tracks];
    const key = (r: Row) => (r.kind === "track" ? r.o : r.c);
    if (sort === "id") all.sort((a, b) => String(a.kind === "track" ? a.o.track_id : a.c.group_id).localeCompare(String(b.kind === "track" ? b.o.track_id : b.c.group_id)));
    else if (sort === "first") all.sort((a, b) => key(a).first - key(b).first);
    else all.sort((a, b) => (b.kind === "track" ? (b.o.status === "open" ? b.o.priority : 0) : b.c.status === "pending" ? b.c.priority : 0)
      - (a.kind === "track" ? (a.o.status === "open" ? a.o.priority : 0) : a.c.status === "pending" ? a.c.priority : 0) || key(a).first - key(b).first);
    return all;
  }, [s.objects, s.cases, s.selectedTrack, s.activeCase?.id, query, status, motion, classes, types, sort]);

  // A hidden tab loses its scroll position; it comes back where the list was.
  const scrolled = useRef(0);
  useEffect(() => {
    const el = body.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      setHeight(el.clientHeight);
      if (el.clientHeight && Math.abs(el.scrollTop - scrolled.current) > 1) el.scrollTop = scrolled.current;
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  // The open item: the open track, or the open camera-seen object without a box.
  const keyOf = (r: Row) => (r.kind === "track" ? r.o.track_id : `case:${r.c.id}`);
  const openKey = s.selectedTrack ?? (s.activeCase?.kind === "missing" ? `case:${s.activeCase.id}` : null);
  const at = openKey ? rows.findIndex((r) => keyOf(r) === openKey) : -1;
  const ex = at >= 0 && folded !== openKey ? at : -1;
  const add = ex >= 0 ? extra : 0;
  const topOf = (i: number) => i * ROW + (ex >= 0 && i > ex ? add : 0);
  const indexAt = (y: number) => (ex < 0 || y < (ex + 1) * ROW ? Math.floor(y / ROW) : y < (ex + 1) * ROW + add ? ex : Math.floor((y - add) / ROW));
  // An object selected anywhere (a box in a view, the palette, next problem) scrolls near the top
  // of the list so its row and detail show; after the next paint, once a hidden tab is back.
  useEffect(() => {
    setFolded(null);
    if (at < 0) return;
    const raf = requestAnimationFrame(() => {
      const el = body.current;
      if (!el || !el.clientHeight) return;
      if (at * ROW < el.scrollTop || at * ROW > el.scrollTop + el.clientHeight * 0.4) {
        el.scrollTop = scrolled.current = Math.max(0, at * ROW - 8);
        setScroll(el.scrollTop);
      }
    });
    return () => cancelAnimationFrame(raf);
  }, [openKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const start = Math.max(0, indexAt(scroll) - 5);
  const end = Math.min(rows.length, indexAt(scroll + height) + 6);
  // The open row stays mounted while scrolled away, so its measured height keeps the rows below in place.
  const shown = Array.from({ length: Math.max(0, end - start) }, (_, k) => start + k);
  if (ex >= 0 && (ex < start || ex >= end)) shown.push(ex);
  const edit = s.mode === "edit" && !s.busy;
  /** Row click: open the object (or unfold it again); the arrow folds and unfolds. */
  const openRow = (r: Row) => {
    const key = keyOf(r);
    setFolded(null);
    if (key === openKey) return;
    if (r.kind === "track") openObject(r.o);
    else void openCase(r.c);
  };
  const toggle = (r: Row) => (keyOf(r) === openKey ? setFolded(folded === openKey ? null : openKey) : openRow(r));
  const stop = (fn: () => void) => (e: React.MouseEvent) => {
    e.stopPropagation();
    fn();
  };
  const arrow = (r: Row, expanded: boolean) => (
    <button className="qa arrow" title={t(expanded ? "tl.collapse" : "tl.expand")} onClick={stop(() => toggle(r))}>
      {expanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
    </button>
  );
  const open = s.objects.filter((o) => o.status === "open").length + s.cases.filter((c) => c.status === "pending").length;
  const statics = s.objects.filter((o) => o.motion === "static").length;
  const flip = (list: string[], v: string) => (list.includes(v) ? list.filter((x) => x !== v) : [...list, v]);

  return (
    <div className="panel">
      <div className="panel-toolbar">
        <div className="row grow" style={{ position: "relative" }}>
          <Search size={13} style={{ position: "absolute", left: 7, color: "var(--faint)" }} />
          <input className="input grow" style={{ paddingLeft: 24 }} placeholder={t("tl.search")} value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={(e) => e.stopPropagation()} />
        </div>
        <select value={sort} onChange={(e) => setSort(e.target.value as never)} title={t("tl.sort")}>
          <option value="priority">{t("tl.sortPriority")}</option>
          <option value="first">{t("tl.sortFirst")}</option>
          <option value="id">{t("tl.sortId")}</option>
        </select>
        {s.mode === "edit" ? <button className="btn sm primary" title="N" onClick={addNewObject}><Plus size={13} /> {t("tl.new")}</button> : null}
      </div>
      <div className="panel-toolbar filters">
        <div className="seg">
          {(["all", "open", "resolved", "clean"] as Status[]).map((k) => (
            <button key={k} className={status === k ? "on" : ""} onClick={() => setStatus(k)}>{t(`tl.status.${k}`)}</button>
          ))}
        </div>
        <div className="seg">
          {(["all", "static", "moving", "uncertain"] as const).map((k) => (
            <button key={k} className={motion === k ? "on" : ""} onClick={() => setMotion(k)}>{k === "all" ? t("tl.motionAll") : t(`motion.${k}`)}</button>
          ))}
        </div>
        <div className="row chips">
          {allClasses.map((c) => (
            <button key={c} className={`chip click ${classes.includes(c) ? "on" : ""}`} onClick={() => setClasses(flip(classes, c))}>
              <span className="sw" style={{ background: classColor(c) }} /> {className(c, lang)}
            </button>
          ))}
        </div>
        {typeCounts.length ? (
          <div className="row chips">
            {typeCounts.map(([k, n]) => (
              <button key={k} className={`chip click problem ${types.includes(k) ? "on" : ""}`} onClick={() => setTypes(flip(types, k))}>{issueName(k, lang)} <b>{n}</b></button>
            ))}
          </div>
        ) : null}
        <div className="muted" style={{ fontSize: 11, width: "100%" }}>
          {t("tl.summary", { n: rows.length, open, statics })}
          {classes.length || types.length || status !== "all" || motion !== "all" || query ? (
            <button className="btn sm ghost" style={{ height: 18, marginLeft: 6 }} onClick={() => { setQuery(""); setStatus("all"); setMotion("all"); setClasses([]); setTypes([]); }}>{t("tl.clear")}</button>
          ) : null}
        </div>
      </div>
      <div className="panel-body" ref={body} onScroll={(e) => {
        const el = e.target as HTMLDivElement;
        // Scroll events while the tab is hidden (scrollTop reset to 0) are not the user's.
        if (!el.clientHeight) return;
        scrolled.current = el.scrollTop;
        setScroll(el.scrollTop);
      }}>
        <div style={{ height: rows.length * ROW + add, position: "relative" }}>
          {shown.map((i) => {
            const r = rows[i];
            const top = topOf(i);
            const expanded = i === ex;
            if (r.kind === "missing") {
              const c = r.c;
              const active = keyOf(r) === openKey;
              return (
                <div key={c.id} role="button" tabIndex={0} className={`list-item obj-row ${active ? "active" : ""} ${expanded ? "expanded" : ""} ${c.status === "done" ? "resolved" : ""}`}
                  style={{ top }} onClick={() => openRow(r)}>
                  <span className="prio" style={{ background: c.status === "pending" ? CATEGORY_COLORS.missing : "transparent" }} />
                  <div className="title">
                    <MotionIcon motion="missing" />
                    <span className="mono ellipsis">{c.group_id ?? c.id}</span>
                    <span className="chip"><span className="sw" style={{ background: classColor(c.class_name) }} />{className(c.class_name, lang)}</span>
                    <span className="grow" />
                    {c.status === "done" ? <span className="edit-mark resolved"><CheckCheck size={11} /> {t("act.caseDone")}</span> : null}
                    <span className="quick">
                      {c.status === "pending" ? <button className="qa ignore" disabled={!edit} title={t("act.ignore")} onClick={stop(() => void decideObject("ignored", c))}><CircleSlash size={14} /></button> : null}
                      {arrow(r, expanded)}
                    </span>
                  </div>
                  <div className="meta">
                    {c.status === "pending" ? <span className="tag" style={{ background: CATEGORY_COLORS.missing + "22", color: CATEGORY_COLORS.missing }}>{t("tl.missedObject")}</span> : null}
                  </div>
                  {expanded ? <Expanded onHeight={setExtra} /> : null}
                </div>
              );
            }
            const o = r.o;
            const active = o.track_id === s.selectedTrack;
            const tags = Object.entries(o.open).sort((a, b) => b[1] - a[1]);
            const color = o.status === "open" ? (o.priority >= 70 ? CATEGORY_COLORS.problem : CATEGORY_COLORS.missing) : o.status === "resolved" ? CATEGORY_COLORS.supported : "transparent";
            return (
              <div key={o.track_id} role="button" tabIndex={0} className={`list-item obj-row ${active ? "active" : ""} ${expanded ? "expanded" : ""}`} style={{ top }} onClick={() => openRow(r)}>
                <span className="prio" style={{ background: color }} />
                <div className="title">
                  <MotionIcon motion={o.motion} />
                  <span className="mono ellipsis">{o.track_id}</span>
                  <span className="chip"><span className="sw" style={{ background: classColor(o.class_name) }} />{className(o.class_name, lang)}</span>
                  {s.trackEdits[o.track_id] ? <span className="tag" style={{ background: "#ffb02022", color: "#ffb020" }}>✎</span> : null}
                  <span className="grow" />
                  {o.status === "resolved" ? <span className="edit-mark resolved"><CheckCheck size={11} /> {t("act.caseDone")}</span> : null}
                  <span className="quick">
                    {o.status === "open" ? (
                      <>
                        <button className="qa ok" disabled={!edit} title={t("act.resolve")} onClick={stop(() => void decideObject("resolved", o.track_id))}><Check size={14} /></button>
                        <button className="qa ignore" disabled={!edit} title={t("act.ignore")} onClick={stop(() => void decideObject("ignored", o.track_id))}><CircleSlash size={14} /></button>
                      </>
                    ) : null}
                    <button className="qa del" disabled={!edit} title={t("dt.deleteTrack")} onClick={stop(() => setConfirm(o.track_id))}><X size={14} /></button>
                    {arrow(r, expanded)}
                  </span>
                </div>
                <div className="meta">
                  {tags.slice(0, 3).map(([k, n]) => (
                    <span key={k} className="tag" style={{ background: color + "1f", color }}>{issueName(k, lang)}{n > 1 ? ` ×${n}` : ""}</span>
                  ))}
                  {tags.length > 3 ? <span className="faint">+{tags.length - 3}</span> : null}
                </div>
                {expanded ? <Expanded onHeight={setExtra} /> : null}
              </div>
            );
          })}
        </div>
      </div>
      {confirm ? (
        <div className="modal-backdrop" onClick={() => setConfirm(null)}>
          <div className="sheet confirm" onClick={(e) => e.stopPropagation()}>
            <h3>{t("dlg.deleteTrack", { id: confirm })}</h3>
            <div className="row" style={{ justifyContent: "flex-end" }}>
              <button className="btn" autoFocus onClick={() => setConfirm(null)}>{t("common.cancel")}</button>
              <button className="btn danger" onClick={() => { const id = confirm; setConfirm(null); void deleteTrack(id); }}><X size={13} /> {t("common.delete")}</button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
