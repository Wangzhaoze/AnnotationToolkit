import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowDownToLine, Compass, Expand, FlipHorizontal2, Minimize2, Ruler } from "lucide-react";
import { boxRotation, estimateYaw, fitToPoints, groundUnder, pointsNearBox, toLidar, wrapAngle } from "../lib/geometry";
import { ROLE_COLORS, className } from "../lib/labels";
import { IN_BOX_COLOR, bucket, palette, scalar, type PointMode } from "../lib/pointColor";
import { markGlyph } from "../lib/boxStyle";
import type { Box } from "../lib/types";
import type { Key } from "../lib/i18n";
import { beginEdit, currentBoxes, editBox, editState, toast, unifySize, updateBox, useI18n, useStudio } from "../store";

type Plane = "top" | "side" | "rear";
// For each view: which local axes map to screen (u right, v up) and the sign of u.
const AXES: Record<Plane, { u: 0 | 1; v: 1 | 2; su: number; title: Key }> = {
  top: { u: 0, v: 1, su: 1, title: "ed.top" },
  side: { u: 0, v: 2, su: 1, title: "ed.side" },
  rear: { u: 1, v: 2, su: -1, title: "ed.rear" },
};
type Drag = { kind: "move" | "edge" | "rotate"; start: Box; px: number; py: number; eu?: number; ev?: number };
type Rel = { c: number[]; s: number[]; dyaw: number };

const size3 = (b: Box) => [b.size.x, b.size.y, b.size.z];

/** ``b`` expressed in the local frame of ``ref`` (centre, size, yaw difference). */
function relative(ref: Box, b: Box): Rel {
  const R0 = boxRotation(ref);
  const d = [b.center.x - ref.center.x, b.center.y - ref.center.y, b.center.z - ref.center.z];
  const c = [R0[0] * d[0] + R0[3] * d[1] + R0[6] * d[2], R0[1] * d[0] + R0[4] * d[1] + R0[7] * d[2], R0[2] * d[0] + R0[5] * d[1] + R0[8] * d[2]];
  return { c, s: size3(b), dyaw: wrapAngle(b.yaw - ref.yaw) };
}

function View({ plane, box, ghost, points, mode, editable, focusTick, onCommitStart }: {
  plane: Plane; box: Box; ghost: Box | null; points: Float32Array | null; mode: PointMode; editable: boolean; focusTick: number; onCommitStart: () => void;
}) {
  const { t } = useI18n();
  const canvas = useRef<HTMLCanvasElement>(null);
  const [dims, setDims] = useState({ w: 300, h: 200 });
  const [zoom, setZoom] = useState(1);
  const drag = useRef<Drag | null>(null);
  const [ref, setRef] = useState<Box>(box);
  const { u: au, v: av, su } = AXES[plane];

  // Keep the reference frame on the box unless a drag is in progress.
  useEffect(() => {
    if (!drag.current) setRef(box);
  }, [box]);
  // Case navigation / F re-centres every view, including this one.
  useEffect(() => { setZoom(1); }, [focusTick]);

  useEffect(() => {
    const el = canvas.current?.parentElement;
    if (!el) return;
    const ro = new ResizeObserver(() => setDims({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Returns around the box (box-local) with the shared colour-map bucket of each.
  const near = useMemo(() => {
    if (!points) return null;
    const expanded = { ...ref, size: { x: ref.size.x + 3, y: ref.size.y + 3, z: ref.size.z + 1.6 } };
    const { local, index } = pointsNearBox(points, expanded, 0);
    const buckets = new Uint8Array(index.length);
    for (let n = 0; n < index.length; n++) {
      const i = index[n] * 4;
      buckets[n] = bucket(scalar(mode, points[i], points[i + 1], points[i + 2], points[i + 3]));
    }
    return { local, buckets };
  }, [points, ref, mode]);

  const extent = Math.max(size3(ref)[au], size3(ref)[av]) + 2.2;
  const scale = (Math.min(dims.w, dims.h) / extent) * zoom;
  const cx = dims.w / 2, cy = dims.h / 2;
  const sx = (l: number[]) => cx + su * l[au] * scale;
  const sy = (l: number[]) => cy - l[av] * scale;

  const local = useMemo(() => relative(ref, box), [box, ref]);
  const ghostRel = useMemo(() => (ghost ? relative(ref, ghost) : null), [ghost, ref]);

  const cornerOf = (rel: Rel, a: number, b: number) => {
    const half = rel.s.map((x) => x / 2);
    const l = [0, 0, 0];
    l[au] = a * half[au]; l[av] = b * half[av];
    if (plane === "top") {
      const cos = Math.cos(rel.dyaw), sin = Math.sin(rel.dyaw);
      const x = l[0] * cos - l[1] * sin, y = l[0] * sin + l[1] * cos;
      l[0] = x; l[1] = y;
    }
    return [l[0] + rel.c[0], l[1] + rel.c[1], l[2] + rel.c[2]];
  };

  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = dims.w * dpr;
    c.height = dims.h * dpr;
    const ctx = c.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, dims.w, dims.h);
    ctx.strokeStyle = "rgba(120,140,170,0.08)";
    ctx.lineWidth = 1;
    const step = scale > 60 ? 0.5 : 1;
    for (let g = -20; g <= 20; g++) {
      const p = g * step * scale;
      ctx.beginPath(); ctx.moveTo(cx + p, 0); ctx.lineTo(cx + p, dims.h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, cy + p); ctx.lineTo(dims.w, cy + p); ctx.stroke();
    }
    const half = local.s.map((x) => x / 2);
    const cos = Math.cos(local.dyaw), sin = Math.sin(local.dyaw);
    const inside = (l: ArrayLike<number>, o: number) => {
      const d = [l[o] - local.c[0], l[o + 1] - local.c[1], l[o + 2] - local.c[2]];
      const x = d[0] * cos + d[1] * sin, y = -d[0] * sin + d[1] * cos;
      return Math.abs(x) <= half[0] && Math.abs(y) <= half[1] && Math.abs(d[2]) <= half[2];
    };
    if (near) {
      // Same colour map as the 3D view: dimmed outside the box, highlighted inside.
      const dim = palette(true);
      const l = near.local;
      for (let n = 0; n < near.buckets.length; n++) {
        const o = n * 3;
        const isIn = editable && inside(l, o);
        ctx.fillStyle = isIn ? IN_BOX_COLOR : dim[near.buckets[n]];
        const r = isIn ? 2.4 : 1.7;
        const p = [l[o], l[o + 1], l[o + 2]];
        ctx.fillRect(sx(p) - r / 2, sy(p) - r / 2, r, r);
      }
    }
    const polygon = (rel: Rel, color: string, width: number, dash: number[] = [], fill?: string) => {
      const pts = [cornerOf(rel, -1, -1), cornerOf(rel, 1, -1), cornerOf(rel, 1, 1), cornerOf(rel, -1, 1)];
      ctx.setLineDash(dash);
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      pts.forEach((p, i) => (i ? ctx.lineTo(sx(p), sy(p)) : ctx.moveTo(sx(p), sy(p))));
      ctx.closePath();
      if (fill) {
        ctx.fillStyle = fill;
        ctx.fill();
      }
      ctx.stroke();
      ctx.setLineDash([]);
    };
    if (ghostRel) polygon(ghostRel, ROLE_COLORS.suggestion, 1.8, [7, 5]);
    // The edited box uses the focus colour shared by every view; a read-only preview uses the suggestion colour.
    const color = editable ? ROLE_COLORS.focus : ROLE_COLORS.suggestion;
    polygon(local, color, 1.8, editable ? [] : [7, 5], editable ? "rgba(255,255,255,0.06)" : undefined);
    if (plane !== "rear") {
      const front = cornerOf(local, 1, 0);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(sx(local.c), sy(local.c)); ctx.lineTo(sx(front), sy(front)); ctx.stroke();
    }
    if (editable) {
      ctx.fillStyle = "#ffffff";
      for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const p = cornerOf(local, a, b);
        ctx.beginPath(); ctx.arc(sx(p), sy(p), 4, 0, Math.PI * 2); ctx.fill();
      }
      if (plane === "top") {
        const k = cornerOf(local, 1, 0);
        const knob = [k[0] + Math.cos(local.dyaw) * 0.8, k[1] + Math.sin(local.dyaw) * 0.8, 0];
        ctx.strokeStyle = ROLE_COLORS.suggestion;
        ctx.beginPath(); ctx.moveTo(sx(k), sy(k)); ctx.lineTo(sx(knob), sy(knob)); ctx.stroke();
        ctx.fillStyle = ROLE_COLORS.suggestion;
        ctx.beginPath(); ctx.arc(sx(knob), sy(knob), 5.5, 0, Math.PI * 2); ctx.fill();
      }
    }
    ctx.fillStyle = "#8a94a7";
    ctx.font = "11px JetBrains Mono, monospace";
    ctx.fillText(`${local.s[au].toFixed(2)} × ${local.s[av].toFixed(2)} m`, 8, dims.h - 8);
  }, [near, local, ghostRel, dims, scale, plane, editable]); // eslint-disable-line react-hooks/exhaustive-deps

  const toLocalXY = (e: React.PointerEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    return [(e.clientX - r.left - cx) / (su * scale), -(e.clientY - r.top - cy) / scale];
  };

  const hitTest = (e: React.PointerEvent): Drag["kind"] | { edge: [number, number] } | null => {
    if (!editable) return null;
    const [mu, mv] = toLocalXY(e);
    const half = local.s.map((x) => x / 2);
    const tol = 8 / scale;
    let du = mu - local.c[au], dv = mv - local.c[av];
    if (plane === "top") {
      const c = Math.cos(-local.dyaw), s = Math.sin(-local.dyaw);
      [du, dv] = [du * c - dv * s, du * s + dv * c];
      if (Math.hypot(du - half[0] - 0.8, dv) < tol * 1.4) return "rotate";
    }
    for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as [number, number][]) {
      if (Math.hypot(du - a * half[au], dv - b * half[av]) < tol) return { edge: [a, b] };
    }
    if (Math.abs(du) <= half[au] + tol && Math.abs(dv) <= half[av] + tol) {
      if (Math.abs(Math.abs(du) - half[au]) < tol) return { edge: [Math.sign(du), 0] };
      if (Math.abs(Math.abs(dv) - half[av]) < tol) return { edge: [0, Math.sign(dv)] };
      return "move";
    }
    return null;
  };

  const onDown = (e: React.PointerEvent) => {
    const hit = hitTest(e);
    if (!hit) return;
    (e.target as Element).setPointerCapture(e.pointerId);
    onCommitStart();
    const [px, py] = toLocalXY(e);
    drag.current = typeof hit === "string" ? { kind: hit, start: box, px, py } : { kind: "edge", start: box, px, py, eu: hit.edge[0], ev: hit.edge[1] };
  };

  const onMove = (e: React.PointerEvent) => {
    const d = drag.current;
    const el = canvas.current;
    if (!d) {
      const hit = el ? hitTest(e) : null;
      if (el) el.style.cursor = hit === "rotate" ? "grab" : hit === "move" ? "move" : hit ? "crosshair" : "default";
      return;
    }
    const [mu, mv] = toLocalXY(e);
    let du = mu - d.px, dv = mv - d.py;
    if (e.shiftKey) {
      du *= 0.2;
      dv *= 0.2;
    }
    const start = d.start;
    const R = boxRotation(ref);
    const delta = [0, 0, 0];
    if (d.kind === "rotate") {
      const yaw = wrapAngle(ref.yaw + Math.atan2(mv - local.c[1], mu - local.c[0]));
      updateBox(start.id, { yaw: e.shiftKey ? start.yaw + wrapAngle(yaw - start.yaw) * 0.2 : yaw });
      return;
    }
    if (d.kind === "move") {
      delta[au] = du; delta[av] = dv;
      updateBox(start.id, { center: toLidar(R, start.center, delta[0], delta[1], delta[2]) });
      return;
    }
    // Edge drag: resize along the dragged axis, keeping the opposite face fixed.
    const sz = size3(start);
    const startYawDelta = wrapAngle(start.yaw - ref.yaw);
    const cs = Math.cos(-startYawDelta), sn = Math.sin(-startYawDelta);
    let pu = du, pv = dv;
    if (plane === "top") [pu, pv] = [du * cs - dv * sn, du * sn + dv * cs];
    const shift = [0, 0, 0];
    if (d.eu) {
      sz[au] = Math.max(0.1, sz[au] + d.eu * pu);
      shift[au] = (d.eu * (sz[au] - size3(start)[au])) / 2;
    }
    if (d.ev) {
      sz[av] = Math.max(0.1, sz[av] + d.ev * pv);
      shift[av] = (d.ev * (sz[av] - size3(start)[av])) / 2;
    }
    updateBox(start.id, { center: toLidar(boxRotation(start), start.center, shift[0], shift[1], shift[2]), size: { x: sz[0], y: sz[1], z: sz[2] } });
  };

  const onUp = () => {
    drag.current = null;
    setRef(box);
  };

  return (
    <>
      <canvas ref={canvas} style={{ width: dims.w, height: dims.h, display: "block" }} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp}
        onWheel={(e) => setZoom((z) => Math.max(0.3, Math.min(6, z * Math.exp(-e.deltaY * 0.0015))))} onDoubleClick={() => setZoom(1)} />
      <div className="view-title">{t(AXES[plane].title)}</div>
    </>
  );
}

export default function BoxEditor() {
  const s = useStudio();
  const { t, lang } = useI18n();
  const box = currentBoxes(s).find((b) => b.id === s.selectedId) ?? null;
  const points = s.data.points;
  // A suggestion hovered in the inspector is drawn as a ghost next to the edited box.
  const ghost = box && s.preview && Math.hypot(s.preview.center.x - box.center.x, s.preview.center.y - box.center.y) < Math.max(box.size.x, 6) ? s.preview : null;

  if (!box) return <div className="panel"><div className="empty">{t(s.selectedTrack ? "ed.noBoxHere" : "ed.empty")}</div></div>;
  const edit = s.mode === "edit";

  const assist = (name: Key, fn: (b: Box) => Box | null) => {
    if (!box) return;
    const next = fn(box);
    if (!next) return toast(t("ed.fitFail", { name: t(name) }), "error");
    editBox(box.id, { center: next.center, size: next.size, yaw: next.yaw });
  };
  const mark = editState(s, box);

  return (
    <div className="panel">
      <div className="panel-toolbar">
        {edit ? <>
            <button className="btn sm" title={t("ed.fitTip")} disabled={!points} onClick={() => assist("ed.fit", (b) => fitToPoints(b, points!, "tight"))}><Minimize2 size={13} /> {t("ed.fit")}</button>
            <button className="btn sm" title={t("ed.growTip")} disabled={!points} onClick={() => assist("ed.grow", (b) => fitToPoints(b, points!, "grow", 0.6))}><Expand size={13} /> {t("ed.grow")}</button>
            <button className="btn sm" title={t("ed.yawTip")} disabled={!points} onClick={() => assist("ed.yaw", (b) => { const yaw = estimateYaw(b, points!); return yaw == null ? null : { ...b, yaw }; })}><Compass size={13} /> {t("ed.yaw")}</button>
            <button className="btn sm" title={t("ed.groundTip")} disabled={!points} onClick={() => assist("ed.ground", (b) => { const g = groundUnder(b, points!); return g == null ? null : { ...b, center: { ...b.center, z: g + b.size.z / 2 } }; })}><ArrowDownToLine size={13} /> {t("ed.ground")}</button>
            <button className="btn sm" title={t("ed.flipTip")} onClick={() => editBox(box.id, (b) => ({ yaw: wrapAngle(b.yaw + Math.PI) }))}><FlipHorizontal2 size={13} /> {t("ed.flip")}</button>
            <button className="btn sm" title={t("ed.trackSizeTip")} disabled={!box.track_id || s.trackDetail?.track_id !== box.track_id} onClick={() => box.track_id && unifySize(box.track_id)}><Ruler size={13} /> {t("ed.trackSize")}</button>
        </> : <span className="muted">{t("ed.viewOnly")}</span>}
        <span className="grow" />
        <span className={`edit-mark ${mark ?? ""}`}>{markGlyph(mark)}{box.track_id} · {className(box.class_name, lang)}</span>
      </div>
      <div className="panel-body editor-body">
        <div className="three-view">
          {(["top", "side", "rear"] as Plane[]).map((plane) => (
            <div key={plane} className={plane}>
              <View plane={plane} box={box} ghost={ghost} points={points} mode={s.view.pointColor} editable={edit} focusTick={s.focusTick} onCommitStart={beginEdit} />
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
