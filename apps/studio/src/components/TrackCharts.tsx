import { useEffect, useMemo, useRef, useState } from "react";
import { Loader2 } from "lucide-react";
import { deg, quatYaw, rad, wrapAngle } from "../lib/geometry";
import { CATEGORY_COLORS, STAGE_COLORS } from "../lib/labels";
import type { TrackDetail } from "../lib/types";
import { setFrame, useI18n, useStudio } from "../store";

/** "12–20, 31, 40–44…": frame runs (1-based) for short summaries. */
export function frameRuns(frames: number[], max = 4) {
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
  return out.slice(0, max).join(", ") + (out.length > max ? "…" : "");
}

/** Coverage of the track over its frames (manual / measured / filled) with issues and the cursor. */
export function TrackStrip({ detail, frame, range, fill }: { detail: TrackDetail; frame: number; range: [number, number]; fill?: number[] }) {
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
export function HeadingSpark({ detail, frame }: { detail: TrackDetail; frame: number }) {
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
export function StaticFill({ tid }: { tid: string }) {
  const pin = useStudio((s) => s.trackEdits[tid]?.motion);
  const { t } = useI18n();
  if (!pin?.static) return null;
  if (pin.spanLoading && !pin.fill) return <span className="hint row"><Loader2 size={11} className="spin" /> {t("tr.fillLoading")}</span>;
  if (pin.spanError) return <span className="hint" style={{ color: CATEGORY_COLORS.problem }}>{t("tr.fillError", { msg: pin.spanError })}</span>;
  const fill = pin.fill ?? [];
  const overlaps = Object.entries(pin.overlaps ?? {});
  const runs = (frames: number[]) => frameRuns(frames);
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

