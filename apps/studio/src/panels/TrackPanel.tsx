import { useEffect, useMemo, useRef, useState } from "react";
import { Anchor, Check, GitMerge, Loader2, Move, Ruler, Search, Spline, Trash2 } from "lucide-react";
import { deg, quatYaw, rad, wrapAngle } from "../lib/geometry";
import { CATEGORY_COLORS, CLASS_ORDER, STAGE_COLORS, className, classColor } from "../lib/labels";
import type { TrackDetail } from "../lib/types";
import {
  apply, currentBoxes, editState, hasPending, openTrack, patchTrack, setFrame, setStatic, setTrackEdit, unifySize, updateBox, useI18n, useStudio, withLabel,
} from "../store";
import NumField from "../components/NumField";
import TrackActions from "../components/TrackActions";

const ROW = 30;

/** Coverage of the track over its frames (manual / measured / filled) with issues and the cursor. */
function TrackStrip({ detail, frame, range, fill }: { detail: TrackDetail; frame: number; range: [number, number]; fill?: number[] }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [w, setW] = useState(300);
  const lo = Math.max(0, Math.min(detail.first, ...(fill ?? [])) - 15), hi = Math.max(detail.last, ...(fill ?? [])) + 15;
  useEffect(() => {
    const el = canvas.current?.parentElement;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1, h = 40;
    c.width = w * dpr;
    c.height = h * dpr;
    const ctx = c.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const x = (f: number) => ((f - lo) / (hi - lo + 1)) * w;
    const bw = Math.max(1, w / (hi - lo + 1));
    ctx.fillStyle = "rgba(127,140,160,0.12)";
    ctx.fillRect(0, 4, w, 16);
    ctx.fillStyle = "rgba(91,140,255,0.18)";
    ctx.fillRect(x(range[0]), 2, Math.max(2, x(range[1] + 1) - x(range[0])), 20);
    for (const b of detail.boxes) {
      ctx.fillStyle = b.manual ? STAGE_COLORS.manual : STAGE_COLORS[b.origin ?? b.stage ?? "measurement"] ?? "#64748b";
      ctx.fillRect(x(b.frame), 4, Math.max(1, bw - (bw > 3 ? 1 : 0)), 16);
    }
    ctx.fillStyle = "rgba(255,176,32,0.55)";
    for (const f of fill ?? []) ctx.fillRect(x(f), 4, Math.max(1, bw - (bw > 3 ? 1 : 0)), 16);
    for (const i of detail.issues) {
      if (i.category === "uncertain") continue;
      ctx.fillStyle = i.status !== "pending" ? CATEGORY_COLORS.decided : i.category === "problem" ? CATEGORY_COLORS.problem : CATEGORY_COLORS.supported;
      ctx.fillRect(x(i.frame), 23, Math.max(1.5, bw), 6);
    }
    ctx.fillStyle = "#fff";
    ctx.fillRect(x(frame), 0, 2, 31);
    ctx.fillStyle = "#8a94a7";
    ctx.font = "10px JetBrains Mono, monospace";
    ctx.fillText(String(lo + 1), 2, 39);
    const end = String(hi + 1);
    ctx.fillText(end, w - ctx.measureText(end).width - 2, 39);
  }, [detail, frame, w, lo, hi, range, fill]);
  return (
    <canvas ref={canvas} style={{ width: "100%", height: 40, cursor: "pointer", display: "block" }}
      onClick={(e) => {
        const r = (e.target as HTMLCanvasElement).getBoundingClientRect();
        setFrame(lo + Math.floor(((e.clientX - r.left) / r.width) * (hi - lo + 1)));
      }} />
  );
}

/** Map-frame heading over the track; jumps of more than 90° (flips) are marked red. */
function HeadingSpark({ detail, frame }: { detail: TrackDetail; frame: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [w, setW] = useState(300);
  const series = useMemo(() => {
    const out: { f: number; y: number; flip: boolean }[] = [];
    let prev: number | null = null, acc = 0;
    for (const r of detail.boxes) {
      if (!r.q) continue;
      const raw = deg(quatYaw(r.q));
      let flip = false;
      if (prev != null) {
        const d = deg(wrapAngle(rad(raw - prev)));
        flip = Math.abs(d) > 90;
        acc += d;
      } else acc = raw;
      prev = raw;
      out.push({ f: r.frame, y: acc, flip });
    }
    return out;
  }, [detail]);
  const drawable = series.length >= 2;
  useEffect(() => {
    const el = canvas.current?.parentElement;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, [drawable]);
  useEffect(() => {
    const c = canvas.current;
    if (!c || !drawable) return;
    const dpr = window.devicePixelRatio || 1, h = 34;
    c.width = w * dpr;
    c.height = h * dpr;
    const ctx = c.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const lo = Math.max(0, detail.first - 15), hi = detail.last + 15;
    const ys = series.map((p) => p.y);
    const ymin = Math.min(...ys), ymax = Math.max(...ys), span = Math.max(10, ymax - ymin);
    const x = (f: number) => ((f - lo) / (hi - lo + 1)) * w;
    const y = (v: number) => h - 4 - ((v - ymin) / span) * (h - 8);
    ctx.strokeStyle = "#5b8cff";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    series.forEach((p, i) => (i ? ctx.lineTo(x(p.f), y(p.y)) : ctx.moveTo(x(p.f), y(p.y))));
    ctx.stroke();
    ctx.fillStyle = CATEGORY_COLORS.problem;
    for (const p of series) if (p.flip) ctx.fillRect(x(p.f) - 2, y(p.y) - 2, 4, 4);
    ctx.fillStyle = "#fff";
    ctx.fillRect(x(frame), 0, 1.5, h);
  }, [series, w, frame, detail.first, detail.last, drawable]);
  if (!drawable) return null;
  return <canvas ref={canvas} className="spark" />;
}

/** Where a static object will be filled in: frames in range with returns, plus frames other tracks hold. */
function StaticFill({ tid }: { tid: string }) {
  const pin = useStudio((s) => s.trackEdits[tid]?.motion);
  const { t } = useI18n();
  if (!pin?.static) return null;
  if (pin.spanLoading && !pin.fill) return <span className="hint row"><Loader2 size={11} className="spin" /> {t("tr.fillLoading")}</span>;
  if (pin.spanError) return <span className="hint" style={{ color: CATEGORY_COLORS.problem }}>{t("tr.fillError", { msg: pin.spanError })}</span>;
  const fill = pin.fill ?? [];
  const overlaps = Object.entries(pin.overlaps ?? {});
  const runs = (frames: number[]) => {
    const out: string[] = [];
    let a = -1, b = -1;
    for (const f of [...frames].sort((x, y) => x - y)) {
      if (f === b + 1) b = f;
      else {
        if (a >= 0) out.push(a === b ? `${a + 1}` : `${a + 1}–${b + 1}`);
        a = b = f;
      }
    }
    if (a >= 0) out.push(a === b ? `${a + 1}` : `${a + 1}–${b + 1}`);
    return out.slice(0, 4).join(", ") + (out.length > 4 ? "…" : "");
  };
  return (
    <div className="static-fill">
      <span>{pin.spanLoading ? <Loader2 size={11} className="spin" /> : null} {fill.length ? t("tr.fillN", { n: fill.length, list: runs(fill) }) : t("tr.fillNone")}</span>
      {pin.hidden ? <span className="hint">{t("tr.fillHidden", { n: pin.hidden })}</span> : null}
      {overlaps.length ? (
        <span className="hint" style={{ color: CATEGORY_COLORS.missing }}>
          {t("tr.fillOverlap", { list: overlaps.map(([id, frames]) => `${id} (${frames.length})`).join(", ") })}
        </span>
      ) : null}
    </div>
  );
}

/** The open object: one row per kind of change, each saying what it applies to. */
function TrackCard({ tid }: { tid: string }) {
  const s = useStudio();
  const { t, lang } = useI18n();
  const detail = s.trackDetail?.track_id === tid ? s.trackDetail : null;
  const te = s.trackEdits[tid];
  const box = currentBoxes(s).find((b) => b.track_id === tid) ?? null;
  const [range, setRange] = useState<[number, number]>([0, 0]);
  const [target, setTarget] = useState("");
  useEffect(() => {
    if (detail) setRange([detail.first, detail.last]);
  }, [detail?.track_id, detail?.first, detail?.last]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { setTarget(""); }, [tid]);

  const pin = te?.motion?.static ? te.motion : null;
  const cls = te?.class_name ?? box?.class_name ?? detail?.class_name ?? "car";
  const isStatic = te?.motion ? te.motion.static : (box?.motion_state ?? detail?.motion_state) === "static";
  const pending = hasPending(s, tid);
  const mark = box ? editState(s, box) : pending ? "edited" : null;
  const [a, b] = range;
  const sizes = detail?.boxes.map((r) => r.s) ?? [];
  const spread = (k: 0 | 1 | 2) => (sizes.length ? Math.max(...sizes.map((x) => x[k])) - Math.min(...sizes.map((x) => x[k])) : 0);
  const varies = !te?.size && (spread(0) > 0.05 || spread(1) > 0.05 || spread(2) > 0.05);
  const size = te?.size ?? box?.size ?? (sizes.length ? { x: sizes[0][0], y: sizes[0][1], z: sizes[0][2] } : null);
  const gaps = detail ? detail.last - detail.first + 1 - detail.count : 0;
  const mergeHints = useMemo(() => {
    const out = new Set<string>();
    for (const c of s.cases) if (c.track_id === tid && c.merge_into) out.add(c.merge_into);
    if (s.activeCase?.track_id === tid && s.activeCase.merge_into) out.add(s.activeCase.merge_into);
    for (const n of s.activeIssue?.nearby_tracks ?? []) if (n.track_id !== tid) out.add(n.track_id);
    const m = s.trackEdits[tid]?.motion;
    if (m?.static) for (const other of Object.keys(m.overlaps ?? {})) out.add(other);
    return [...out].slice(0, 5);
  }, [s.cases, s.activeCase, s.activeIssue, tid]);
  const setSize = (k: "x" | "y" | "z", v: number) => {
    if (!size) return;
    const next = { ...size, [k]: Math.max(0.1, v) };
    if (box) updateBox(box.id, { size: next });
    else patchTrack(tid, { size: next });
  };

  return (
    <div className="track-card">
      <div className="track-head">
        <span style={{ width: 10, height: 10, borderRadius: 3, background: classColor(cls) }} />
        <b className="mono">{tid}</b>
        <span className="chip">{className(cls, lang)}</span>
        <span className="chip">{t(isStatic ? "insp.static" : "insp.dynamic")}</span>
        {mark === "new" || mark === "edited" ? <span className={`edit-mark ${mark}`}>{t(mark === "new" ? "insp.new" : "insp.unsaved")}</span> : null}
        <span className="grow" />
        <TrackActions />
      </div>
      {!detail ? (
        <div className="muted row" style={{ marginBottom: 8 }}>{s.tracks.some((x) => x.track_id === tid) ? <><Loader2 size={12} className="spin" /> {t("common.loading")}</> : t("tr.newObject")}</div>
      ) : null}
      <dl className="track-rows">
        <dt>{t("tr.rowClass")}</dt>
        <dd>
          <div className="row">
            {CLASS_ORDER.map((c) => (
              <button key={c} className={`chip click ${cls === c ? "on" : ""}`} onClick={() => c !== cls && setTrackEdit(tid, { class_name: c })}>
                <span className="sw" style={{ background: classColor(c) }} /> {className(c, lang)}
              </button>
            ))}
          </div>
          <span className="hint">{t("tr.classHint")}{detail?.class_flicker && !te?.class_name ? <b style={{ color: CATEGORY_COLORS.lidar }}> · {t("tr.flicker")}</b> : null}</span>
        </dd>

        {detail ? (
          <>
            <dt>{t("tr.rowRange")}</dt>
            <dd>
              <span className="mono" style={{ fontSize: 11.5 }}>
                {t("tr.span", { a: detail.first + 1, b: detail.last + 1, n: detail.count })}
                {gaps > 0 ? <span style={{ color: CATEGORY_COLORS.missing }}> · {t("tr.gaps", { n: gaps })}</span> : null}
              </span>
              <TrackStrip detail={detail} frame={s.frame} range={range} fill={pin?.fill} />
              <div className="row">
                <input className="input mono" style={{ width: 62 }} type="number" value={a + 1} onChange={(e) => setRange([Number(e.target.value) - 1, b])} onKeyDown={(e) => e.stopPropagation()} />
                <span className="faint">–</span>
                <input className="input mono" style={{ width: 62 }} type="number" value={b + 1} onChange={(e) => setRange([a, Number(e.target.value) - 1])} onKeyDown={(e) => e.stopPropagation()} />
                <button className="btn sm ghost" title={t("tr.startTip")} onClick={() => setRange([s.frame, b])}>{t("tr.start")}</button>
                <button className="btn sm ghost" title={t("tr.endTip")} onClick={() => setRange([a, s.frame])}>{t("tr.end")}</button>
              </div>
              <div className="row">
                <button className="btn sm" title={t("tr.interpTip")} disabled={s.busy}
                  onClick={() => void apply(withLabel("label.interp", { id: tid, a: a + 1, b: b + 1 }, { kind: "interpolate", track_ops: [{ op: "interpolate", track_id: tid, from: a, to: b }] }))}><Spline size={12} /> {t("tr.interp")}</button>
                <button className="btn sm" title={t("tr.acceptRangeTip")} disabled={s.busy}
                  onClick={() => void apply(withLabel("label.acceptRange", { id: tid }, { kind: "accept", decision: "accepted", resolve_tracks: [tid], track_ops: [{ op: "accept", track_id: tid, range: [a, b] }] }))}><Check size={12} /> {t("tr.acceptRange")}</button>
                <button className="btn sm danger" disabled={s.busy}
                  onClick={() => window.confirm(t("tr.confirmDelete", { id: tid, a: a + 1, b: b + 1 })) && void apply(withLabel("label.deleteRange", { id: tid, a: a + 1, b: b + 1 }, { kind: "delete_track", track_ops: [{ op: "delete", track_id: tid, range: [a, b] }], resolve_tracks: [tid] }))}><Trash2 size={12} /> {t("tr.deleteRange")}</button>
              </div>
              <span className="hint">{t("tr.rangeHint")}</span>
            </dd>
          </>
        ) : null}

        <dt>{t("tr.rowActions")}</dt>
        <dd>
          <div className="row">
            <button className="btn sm" title={t("tr.unifyTip")} disabled={!detail} onClick={() => unifySize(tid)}><Ruler size={12} /> {t("tr.unify")}</button>
            <button className={`btn sm ${isStatic ? "on" : ""}`} title={t(isStatic ? "tr.dynamicTip" : "tr.staticTip")} onClick={() => setStatic(tid, !isStatic)}>
              {isStatic ? <><Move size={12} /> {t("tr.setDynamic")}</> : <><Anchor size={12} /> {t("tr.setStatic")}</>}
            </button>
          </div>
          {pin ? <StaticFill tid={tid} /> : null}
          <span className="hint">{t("tr.actionsHint")}</span>
        </dd>

        {detail ? (
          <>
            <dt>{t("tr.rowMerge")}</dt>
            <dd>
              {mergeHints.length ? (
                <div className="row">
                  {mergeHints.map((m) => <button key={m} className={`chip click ${target === m ? "on" : ""}`} onClick={() => setTarget(m)}>{m}</button>)}
                </div>
              ) : null}
              <div className="row" style={{ flexWrap: "nowrap" }}>
                <input className="input mono grow" placeholder={t("tr.mergePlaceholder")} value={target} onChange={(e) => setTarget(e.target.value)} onKeyDown={(e) => e.stopPropagation()} />
                <button className="btn sm" disabled={!target.trim() || target.trim() === tid || s.busy} title={t("tr.mergeTip")}
                  onClick={() => void apply(withLabel("label.merge", { id: tid, target: target.trim() }, { kind: "merge_track", track_ops: [{ op: "relabel", track_id: tid, new_track_id: target.trim(), interpolate_gap: true }] }))}><GitMerge size={12} /> {t("tr.merge")}</button>
              </div>
            </dd>
          </>
        ) : null}

        <dt>{t("tr.rowGeometry")}</dt>
        <dd>
          <div className="geo-label">{t("tr.geoSize")}{varies ? <span style={{ color: CATEGORY_COLORS.missing }}>{t("tr.sizeVaries", { l: spread(0).toFixed(2) })}</span> : null}</div>
          {size ? (
            <div className="num-grid">
              <NumField label="L" value={size.x} step={0.02} onChange={(v) => setSize("x", v)} />
              <NumField label="W" value={size.y} step={0.02} onChange={(v) => setSize("y", v)} />
              <NumField label="H" value={size.z} step={0.02} onChange={(v) => setSize("z", v)} />
            </div>
          ) : null}
          <div className="geo-label">{t(isStatic ? "tr.geoPoseStatic" : "tr.geoPose")}{!box ? <span>· {t("tr.notInFrame")}</span> : null}</div>
          <div className="num-grid">
            <NumField label="X" value={box?.center.x ?? 0} step={0.02} disabled={!box} onChange={(v) => box && updateBox(box.id, (x) => ({ center: { ...x.center, x: v } }))} />
            <NumField label="Y" value={box?.center.y ?? 0} step={0.02} disabled={!box} onChange={(v) => box && updateBox(box.id, (x) => ({ center: { ...x.center, y: v } }))} />
            <NumField label="Yaw" suffix="°" value={deg(box?.yaw ?? 0)} step={0.5} disabled={!box} onChange={(v) => box && updateBox(box.id, { yaw: wrapAngle(rad(v)) })} />
          </div>
          {detail ? (
            <>
              <div className="geo-label">{t("tr.geoHeading")}</div>
              <HeadingSpark detail={detail} frame={s.frame} />
            </>
          ) : null}
        </dd>
      </dl>
    </div>
  );
}

export default function TrackPanel() {
  const s = useStudio();
  const { t, lang } = useI18n();
  const [query, setQuery] = useState("");
  const [scroll, setScroll] = useState(0);
  const [height, setHeight] = useState(400);
  const body = useRef<HTMLDivElement>(null);
  const tracks = useMemo(() => {
    const q = query.trim().toLowerCase();
    return s.tracks.filter((x) => !q || x.track_id.toLowerCase().includes(q) || x.class_name.includes(q));
  }, [s.tracks, query]);
  useEffect(() => {
    const el = body.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setHeight(el.clientHeight));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  // Keep the open track in view (case clicks open tracks from elsewhere).
  useEffect(() => {
    const el = body.current;
    const at = tracks.findIndex((x) => x.track_id === s.selectedTrack);
    if (!el || at < 0) return;
    if (at * ROW < el.scrollTop || (at + 1) * ROW > el.scrollTop + el.clientHeight) el.scrollTop = Math.max(0, at * ROW - el.clientHeight / 2);
  }, [s.selectedTrack, tracks]);
  const start = Math.max(0, Math.floor(scroll / ROW) - 5);
  const end = Math.min(tracks.length, start + Math.ceil(height / ROW) + 10);

  return (
    <div className="panel">
      {s.selectedTrack ? <TrackCard tid={s.selectedTrack} /> : <div className="muted" style={{ padding: "10px 12px" }}>{t("tr.pick")}</div>}
      <div className="panel-toolbar">
        <div className="row grow" style={{ position: "relative" }}>
          <Search size={13} style={{ position: "absolute", left: 7, color: "var(--faint)" }} />
          <input className="input grow" style={{ paddingLeft: 24 }} placeholder={t("tr.search", { n: s.tracks.length })} value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={(e) => e.stopPropagation()} />
        </div>
      </div>
      <div className="panel-body" ref={body} onScroll={(e) => setScroll((e.target as HTMLDivElement).scrollTop)}>
        <div style={{ height: tracks.length * ROW, position: "relative" }}>
          {tracks.slice(start, end).map((x, k) => {
            const i = start + k;
            const active = x.track_id === s.selectedTrack;
            const inFrame = s.frame >= x.first && s.frame <= x.last;
            return (
              <button key={x.track_id} className={`list-item ${active ? "active" : ""}`} style={{ position: "absolute", top: i * ROW, height: ROW, padding: "0 10px", display: "flex", alignItems: "center", gap: 8 }}
                onClick={() => void openTrack(x.track_id, inFrame ? s.frame : x.first)}>
                <span style={{ width: 8, height: 8, borderRadius: 2, background: classColor(x.class_name), flex: "none" }} />
                <span className="mono" style={{ width: 96 }}>{x.track_id}</span>
                <span className="muted" style={{ width: 76 }}>{className(x.class_name, lang)}</span>
                <span className="faint mono grow" style={{ fontSize: 11 }}>{x.first + 1}–{x.last + 1}</span>
                {x.motion_state === "static" ? <Anchor size={11} className="faint" /> : null}
                {s.trackEdits[x.track_id] ? <span className="tag" style={{ background: "#ffb02022", color: "#ffb020" }}>✎</span> : null}
                {x.manual ? <span className="tag" style={{ background: "#b98cff22", color: "#b98cff" }}>{t("tr.manualN", { n: x.manual })}</span> : null}
                {inFrame ? <span style={{ width: 6, height: 6, borderRadius: 3, background: "var(--accent)" }} title={t("tr.visible")} /> : null}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
