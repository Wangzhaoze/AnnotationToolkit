import { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Pause, Play, ZoomOut } from "lucide-react";
import { CATEGORY_COLORS, classColor } from "../lib/labels";
import type { Key } from "../lib/i18n";
import { setFrame, setState, step, togglePlay, useI18n, useStudio } from "../store";

const ROWS = [
  { key: "track", label: "tl.track", h: 9 },
  { key: "problem", label: "tl.problem", h: 9 },
  { key: "missing", label: "tl.missing", h: 7 },
  { key: "lidar", label: "tl.lidar", h: 7 },
  { key: "decided", label: "tl.decided", h: 6 },
  { key: "density", label: "tl.density", h: 16 },
] as const satisfies readonly { key: string; label: Key; h: number }[];
const LABEL_W = 46;

export default function Timeline() {
  const s = useStudio();
  const { t } = useI18n();
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 800, h: 90 });
  const [range, setRange] = useState<[number, number] | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const scrubbing = useRef(false);
  const n = s.session?.sequence.total_frames ?? 1;
  const [lo, hi] = range ?? [0, n - 1];

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const xOf = (f: number) => LABEL_W + ((f - lo) / Math.max(1, hi - lo + 1)) * (size.w - LABEL_W);
  const frameAt = (x: number) => Math.round(lo + ((x - LABEL_W) / (size.w - LABEL_W)) * (hi - lo + 1) - 0.5);

  useEffect(() => {
    const c = canvas.current;
    const o = s.overview;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = size.w * dpr;
    c.height = size.h * dpr;
    const ctx = c.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size.w, size.h);
    const style = getComputedStyle(document.documentElement);
    const faint = style.getPropertyValue("--faint").trim() || "#5a6377";
    const panel3 = style.getPropertyValue("--panel-3").trim() || "#1b2130";
    const W = size.w - LABEL_W;
    const bins = Math.max(1, Math.floor(W));
    const per = (hi - lo + 1) / bins;
    const agg = (arr: number[] | boolean[] | null | undefined, b: number) => {
      if (!arr) return 0;
      let m = 0;
      const a = Math.floor(lo + b * per), z = Math.max(a + 1, Math.floor(lo + (b + 1) * per));
      for (let f = a; f < z && f < arr.length; f++) m = Math.max(m, Number(arr[f]));
      return m;
    };
    let y = 4;
    ctx.font = "10px Inter, sans-serif";
    const track = s.trackDetail && s.trackDetail.track_id === s.selectedTrack ? s.trackDetail : null;
    const trackFrames = new Uint8Array(n);
    if (track) for (const b of track.boxes) trackFrames[b.frame] = b.manual ? 2 : 1;
    const trackIssues = new Uint8Array(n);
    if (track) for (const i of track.issues) if (i.category === "problem" && i.status === "pending") trackIssues[i.frame] = 1;
    let maxBoxes = 1;
    if (o) for (const v of o.boxes) maxBoxes = Math.max(maxBoxes, v);
    for (const row of ROWS) {
      ctx.fillStyle = faint;
      ctx.fillText(t(row.label), 6, y + row.h - 1);
      ctx.fillStyle = panel3;
      ctx.fillRect(LABEL_W, y, W, row.h);
      for (let b = 0; b < bins; b++) {
        const x = LABEL_W + b;
        if (row.key === "track") {
          if (!track) continue;
          const v = agg(trackFrames as unknown as number[], b);
          if (v) {
            ctx.fillStyle = v === 2 ? CATEGORY_COLORS.manual : classColor(track.class_name);
            ctx.fillRect(x, y, 1, row.h);
          }
          if (agg(trackIssues as unknown as number[], b)) {
            ctx.fillStyle = CATEGORY_COLORS.problem;
            ctx.fillRect(x, y + row.h - 3, 1, 3);
          }
        } else if (row.key === "density") {
          const v = agg(o?.boxes, b) / maxBoxes;
          ctx.fillStyle = "rgba(91,140,255,0.45)";
          ctx.fillRect(x, y + row.h * (1 - v), 1, row.h * v);
          const m = agg(o?.manual, b);
          if (m) {
            ctx.fillStyle = CATEGORY_COLORS.manual;
            ctx.fillRect(x, y + row.h - 2, 1, 2);
          }
        } else {
          const arr = o ? (o[row.key] as number[]) : null;
          const v = agg(arr, b);
          if (!v) continue;
          const alpha = Math.min(1, 0.35 + v * 0.22);
          ctx.globalAlpha = alpha;
          ctx.fillStyle = row.key === "problem" ? CATEGORY_COLORS.problem : row.key === "missing" ? CATEGORY_COLORS.missing : row.key === "lidar" ? CATEGORY_COLORS.lidar : CATEGORY_COLORS.decided;
          ctx.fillRect(x, y, 1, row.h);
          ctx.globalAlpha = 1;
        }
      }
      y += row.h + 3;
    }
    if (o?.nav_review) {
      ctx.fillStyle = "rgba(255,209,102,0.5)";
      for (let b = 0; b < bins; b++) if (agg(o.nav_review, b)) ctx.fillRect(LABEL_W + b, size.h - 3, 1, 3);
    }
    // active case span
    if (s.activeCase) {
      const a = xOf(s.activeCase.first), z = xOf(s.activeCase.last + 1);
      ctx.strokeStyle = "rgba(255,255,255,0.5)";
      ctx.setLineDash([3, 3]);
      ctx.strokeRect(a, 2, Math.max(2, z - a), y - 4);
      ctx.setLineDash([]);
    }
    // draft frames
    ctx.fillStyle = CATEGORY_COLORS.missing;
    for (const f of Object.keys(s.drafts).map(Number)) if (f >= lo && f <= hi) ctx.fillRect(xOf(f), 0, 2, 4);
    // playhead
    const px = xOf(s.frame + 0.5);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(px - 1, 0, 2, size.h);
    if (hover != null) {
      ctx.fillStyle = "rgba(255,255,255,0.35)";
      ctx.fillRect(xOf(hover + 0.5), 0, 1, size.h);
    }
  }, [s.overview, s.frame, s.trackDetail, s.selectedTrack, s.activeCase, s.drafts, size, lo, hi, hover, n, t]); // eslint-disable-line react-hooks/exhaustive-deps

  const fromEvent = (e: React.PointerEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    return Math.max(0, Math.min(n - 1, frameAt(e.clientX - r.left)));
  };

  const onWheel = (e: React.WheelEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    const at = frameAt(e.clientX - r.left);
    if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
      const span = hi - lo;
      const d = Math.round((e.deltaX || e.deltaY) * span * 0.002);
      const a = Math.max(0, Math.min(n - 1 - span, lo + d));
      setRange([a, a + span]);
      return;
    }
    const k = Math.exp(e.deltaY * 0.0018);
    const span = Math.max(40, Math.min(n, (hi - lo + 1) * k));
    const t = (at - lo) / Math.max(1, hi - lo);
    let a = Math.round(at - t * span);
    a = Math.max(0, Math.min(n - span, a));
    setRange(span >= n ? null : [a, Math.round(a + span - 1)]);
  };

  const o = s.overview;
  const tip = hover != null && o ? t("tl.tip", { f: hover + 1, b: o.boxes[hover], p: o.problem[hover], m: o.missing[hover], l: o.lidar[hover] }) : null;
  const ts = s.timeline[s.frame]?.timestamp;

  return (
    <div className="timeline">
      <div className="timeline-controls">
        <div className="row">
          <button className="btn icon sm ghost" title={t("tl.prev")} onClick={() => step(-1)}><ChevronLeft size={15} /></button>
          <button className="btn icon sm primary" title={t("tl.play")} onClick={() => togglePlay()}>{s.playing ? <Pause size={13} /> : <Play size={13} />}</button>
          <button className="btn icon sm ghost" title={t("tl.next")} onClick={() => step(1)}><ChevronRight size={15} /></button>
        </div>
        <div className="row">
          <input className="input mono frame-input" value={s.frame + 1} onChange={(e) => { const v = Number(e.target.value); if (Number.isFinite(v)) setFrame(v - 1); }} onKeyDown={(e) => e.stopPropagation()} />
          <span className="faint mono">/ {n}</span>
        </div>
        <div className="row">
          <select className="input" style={{ height: 22, fontSize: 11 }} value={s.speed} onChange={(e) => setState({ speed: Number(e.target.value) })}>
            {[0.25, 0.5, 1, 2, 4].map((v) => <option key={v} value={v}>{v}×</option>)}
          </select>
          {range ? <button className="btn icon sm ghost" title={t("tl.fullRange")} onClick={() => setRange(null)}><ZoomOut size={13} /></button> : null}
        </div>
      </div>
      <div className="timeline-canvas" ref={wrap}>
        <canvas ref={canvas} style={{ width: size.w, height: size.h }}
          onPointerDown={(e) => { (e.target as Element).setPointerCapture(e.pointerId); scrubbing.current = true; setFrame(fromEvent(e)); }}
          onPointerMove={(e) => { const f = fromEvent(e); setHover(f); if (scrubbing.current) setFrame(f); }}
          onPointerUp={() => (scrubbing.current = false)}
          onPointerLeave={() => setHover(null)}
          onWheel={onWheel} />
        <div style={{ position: "absolute", right: 8, top: 2, fontSize: 10.5, pointerEvents: "none" }} className="muted mono">
          {tip ?? (ts ? new Date(ts * 1000).toISOString().replace("T", " ").slice(0, 23) : "")}
          {range ? ` · ${t("tl.window", { a: lo + 1, b: hi + 1 })}` : ""}
        </div>
      </div>
    </div>
  );
}
