import { useEffect, useRef, useState } from "react";
import { Loader2 } from "lucide-react";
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

/**
 * The track over its frames, colours only: boxes by origin (detected, filled, manual), frames
 * without a box, problems below, the shown frame as a line. Hover names the frame; click goes there.
 */
export function TrackStrip({ detail, frame, fill }: { detail: TrackDetail; frame: number; fill?: number[] }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [w, setW] = useState(300);
  const [hover, setHover] = useState<number | null>(null);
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
    const dpr = window.devicePixelRatio || 1, h = 30;
    c.width = w * dpr;
    c.height = h * dpr;
    const ctx = c.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const x = (f: number) => ((f - lo) / (hi - lo + 1)) * w;
    const bw = Math.max(1, w / (hi - lo + 1));
    ctx.fillStyle = "rgba(127,140,160,0.12)";
    ctx.fillRect(0, 4, w, 16);
    ctx.fillStyle = "rgba(127,140,160,0.22)";
    ctx.fillRect(x(detail.first), 4, Math.max(2, x(detail.last + 1) - x(detail.first)), 16);
    for (const b of detail.boxes) {
      ctx.fillStyle = b.manual ? STAGE_COLORS.manual : STAGE_COLORS[b.origin ?? b.stage ?? "measurement"] ?? "#64748b";
      ctx.fillRect(x(b.frame), 4, Math.max(1, bw - (bw > 3 ? 1 : 0)), 16);
    }
    ctx.fillStyle = "rgba(255,176,32,0.55)";
    for (const f of fill ?? []) ctx.fillRect(x(f), 4, Math.max(1, bw - (bw > 3 ? 1 : 0)), 16);
    for (const i of detail.issues) {
      if (i.category === "uncertain") continue;
      ctx.fillStyle = i.status !== "pending" ? CATEGORY_COLORS.decided : i.category === "problem" ? CATEGORY_COLORS.problem : CATEGORY_COLORS.supported;
      ctx.fillRect(x(i.frame), 23, Math.max(1.5, bw), 5);
    }
    ctx.fillStyle = "#fff";
    ctx.fillRect(x(frame), 0, 2, h);
  }, [detail, frame, w, lo, hi, fill]);
  const at = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    return lo + Math.floor(((e.clientX - r.left) / r.width) * (hi - lo + 1));
  };
  return (
    <canvas ref={canvas} className="track-strip" title={hover != null ? String(hover + 1) : undefined}
      onMouseMove={(e) => setHover(at(e))} onMouseLeave={() => setHover(null)} onClick={(e) => setFrame(at(e))} />
  );
}

/** Where a static object will be filled in: frames in range with returns, plus frames other tracks hold. */
export function StaticFill({ tid }: { tid: string }) {
  const pin = useStudio((s) => s.trackEdits[tid]?.motion);
  const { t } = useI18n();
  if (!pin?.static) return null;
  if (pin.spanLoading && !pin.fill) return <Loader2 size={12} className="spin" />;
  if (pin.spanError) return <span className="chip" style={{ color: CATEGORY_COLORS.problem }}>{pin.spanError}</span>;
  const fill = pin.fill ?? [];
  const overlaps = Object.entries(pin.overlaps ?? {});
  return (
    <div className="static-fill row chips">
      {pin.spanLoading ? <Loader2 size={11} className="spin" /> : null}
      <span className="chip" title={frameRuns(fill)}>{t("tr.fillN", { n: fill.length })}</span>
      {pin.hidden ? <span className="chip">{t("tr.fillHidden", { n: pin.hidden })}</span> : null}
      {overlaps.map(([id, frames]) => <span key={id} className="chip mono" style={{ color: CATEGORY_COLORS.missing }}>{id} ×{frames.length}</span>)}
    </div>
  );
}

