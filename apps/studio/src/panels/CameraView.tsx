import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Crosshair, Layers, Maximize, ScanEye, Tag } from "lucide-react";
import { api } from "../lib/api";
import { FADED, boxColor, boxLabelText, boxStates, hasAttention } from "../lib/boxStyle";
import { boxRotation, projectBoxEdges, projectPoint, projectionMatrix } from "../lib/geometry";
import { ROLE_COLORS } from "../lib/labels";
import { BUCKETS, IN_BOX_COLOR, bucket, palette, scalar } from "../lib/pointColor";
import type { Box, Instance } from "../lib/types";
import { confirmTrack, currentBoxes, editState, ensureCameraImage, registerCamera, revertTrack, select, setView, trackActionState, useI18n, useStudio } from "../store";
import PointLegend from "../components/PointLegend";

type ViewT = { k: number; x: number; y: number };

function bboxOf(edges: [number, number, number, number][]) {
  const xs = edges.flatMap((e) => [e[0], e[2]]), ys = edges.flatMap((e) => [e[1], e[3]]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

export default function CameraView() {
  const s = useStudio();
  const { t, lang } = useI18n();
  const stage = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const photo = useRef<HTMLCanvasElement>(null);
  const [view, setViewT] = useState<ViewT>({ k: 0.4, x: 0, y: 0 });
  const [instances, setInstances] = useState<{ frame: number; items: Instance[] } | null>(null);
  const [labels, setLabels] = useState(true);
  const drag = useRef<{ x: number; y: number; vx: number; vy: number; moved: boolean } | null>(null);
  const fitted = useRef(false);
  const boxes = currentBoxes(s);
  const cal = s.data.calibration;
  const W = cal?.camera_rgb_intrinsics?.width ?? 1936;
  const H = cal?.camera_rgb_intrinsics?.height ?? 1216;
  const sid = s.sid;
  const available = s.timeline[s.frame]?.camera?.rgb?.available !== false;
  const selected = boxes.find((b) => b.id === s.selectedId) ?? null;

  // The camera frame arrives with the LiDAR frame (store), already decoded: both change together.
  useEffect(() => registerCamera(), []);
  useEffect(() => {
    if (available) ensureCameraImage();
  }, [s.data.frame, s.data.loading, s.data.image, available]);
  useEffect(() => {
    const c = photo.current;
    const image = s.data.image;
    if (!c || !image) return;
    if (c.width !== W || c.height !== H) {
      c.width = W;
      c.height = H;
    }
    c.getContext("2d")!.drawImage(image, 0, 0, W, H);
  }, [s.data.image, W, H]);

  // SAM3 masks are heavy (rendered per frame on the server): only shown while paused.
  const masksOn = s.view.masks && !s.playing;
  useEffect(() => {
    if (!sid || !masksOn || !s.session?.review) return;
    let live = true;
    api.instances(sid, s.frame).then((r) => live && setInstances({ frame: s.frame, items: r.instances })).catch(() => live && setInstances(null));
    return () => {
      live = false;
    };
  }, [sid, s.frame, masksOn, s.session?.review]);

  const fit = useCallback(() => {
    const el = stage.current;
    if (!el) return;
    const k = Math.min(el.clientWidth / W, el.clientHeight / H);
    setViewT({ k, x: (el.clientWidth - W * k) / 2, y: (el.clientHeight - H * k) / 2 });
  }, [W, H]);

  useEffect(() => {
    const el = stage.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      if (!fitted.current) {
        fit();
        fitted.current = el.clientWidth > 0;
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [fit]);

  const states = useMemo(() => boxStates(boxes, s.data.issues), [boxes, s.data.issues]);
  const projected = useMemo(() => {
    if (!cal) return [];
    const P = projectionMatrix(cal);
    const T = cal.camera_rgb_lidar_to_camera;
    return boxes
      .map((b) => {
        const edges = projectBoxEdges(P, T, b);
        if (!edges.length) return null;
        const bbox = bboxOf(edges);
        if (bbox[2] < 0 || bbox[0] > W || bbox[3] < 0 || bbox[1] > H) return null;
        const depth = projectPoint(P, T, b.center.x, b.center.y, b.center.z)?.[2] ?? 999;
        return { box: b, edges, bbox, depth };
      })
      .filter(Boolean) as { box: Box; edges: [number, number, number, number][]; bbox: number[]; depth: number }[];
  }, [boxes, cal, W, H]);

  // Projected LiDAR returns, coloured exactly like the 3D view (cached per frame and colour mode).
  const cloud = useMemo(() => {
    if (!cal || !s.data.points || !s.view.cameraPoints) return null;
    const P = projectionMatrix(cal);
    const T = cal.camera_rgb_lidar_to_camera;
    const pts = s.data.points;
    const u: number[] = [], v: number[] = [], k: number[] = [], idx: number[] = [];
    for (let i = 0; i < pts.length; i += 4) {
      const p = projectPoint(P, T, pts[i], pts[i + 1], pts[i + 2]);
      if (!p || p[0] < 0 || p[0] >= W || p[1] < 0 || p[1] >= H) continue;
      u.push(p[0]); v.push(p[1]); idx.push(i);
      k.push(bucket(scalar(s.view.pointColor, pts[i], pts[i + 1], pts[i + 2], pts[i + 3])));
    }
    return { u, v, k, idx };
  }, [cal, s.data.points, s.view.cameraPoints, s.view.pointColor, W, H]);

  const previewEdges = useMemo(() => (s.preview && cal ? projectBoxEdges(projectionMatrix(cal), cal.camera_rgb_lidar_to_camera, s.preview) : []), [s.preview, cal]);

  // Overlay drawing.
  useEffect(() => {
    const c = canvas.current;
    if (!c || !cal) return;
    if (c.width !== W || c.height !== H) {
      c.width = W;
      c.height = H;
    }
    const ctx = c.getContext("2d")!;
    ctx.clearRect(0, 0, W, H);
    const P = projectionMatrix(cal);
    const T = cal.camera_rgb_lidar_to_camera;
    const unit = 1 / Math.max(view.k, 0.15);
    if (cloud && s.data.points) {
      const pts = s.data.points;
      const r = Math.max(1, (s.view.pointSize * 0.7) / Math.max(view.k, 0.25));
      const lit = palette(false), dim = palette(true);
      const R = selected ? boxRotation(selected) : null;
      const half = selected ? [selected.size.x / 2 + 0.04, selected.size.y / 2 + 0.04, selected.size.z / 2 + 0.04] : null;
      const groups: number[][] = Array.from({ length: BUCKETS * 2 + 1 }, () => []);
      for (let n = 0; n < cloud.u.length; n++) {
        let g = cloud.k[n];
        if (R && half && selected) {
          const i = cloud.idx[n];
          const dx = pts[i] - selected.center.x, dy = pts[i + 1] - selected.center.y, dz = pts[i + 2] - selected.center.z;
          const lx = R[0] * dx + R[3] * dy + R[6] * dz, ly = R[1] * dx + R[4] * dy + R[7] * dz, lz = R[2] * dx + R[5] * dy + R[8] * dz;
          g = Math.abs(lx) <= half[0] && Math.abs(ly) <= half[1] && Math.abs(lz) <= half[2] ? BUCKETS * 2 : BUCKETS + g;
        }
        groups[g].push(n);
      }
      groups.forEach((members, g) => {
        if (!members.length) return;
        ctx.fillStyle = g === BUCKETS * 2 ? IN_BOX_COLOR : g >= BUCKETS ? dim[g - BUCKETS] : lit[g];
        const rr = g === BUCKETS * 2 ? r * 1.5 : r;
        for (const n of members) ctx.fillRect(cloud.u[n] - rr / 2, cloud.v[n] - rr / 2, rr, rr);
      });
    }
    if (masksOn && instances?.frame === s.frame && labels) {
      ctx.font = `600 ${Math.round(12 * unit)}px Inter, sans-serif`;
      for (const inst of instances.items) {
        const [x1, y1, x2, y2] = inst.bbox;
        ctx.setLineDash([6 * unit, 4 * unit]);
        ctx.strokeStyle = "rgba(255,255,255,0.35)";
        ctx.lineWidth = unit;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.setLineDash([]);
        ctx.fillStyle = "rgba(255,255,255,0.7)";
        ctx.fillText(`${inst.class_name} ${inst.score.toFixed(2)}`, x1 + 3 * unit, y2 - 4 * unit);
      }
    }
    const drawEdges = (edges: [number, number, number, number][], color: string, width: number, dash: number[] = []) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width * unit;
      ctx.setLineDash(dash.map((d) => d * unit));
      ctx.beginPath();
      for (const [a, b, c2, d] of edges) {
        ctx.moveTo(a, b);
        ctx.lineTo(c2, d);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    };
    const tag = (text: string, x: number, y: number, color: string) => {
      ctx.font = `600 ${Math.round(12 * unit)}px Inter, sans-serif`;
      const w = ctx.measureText(text).width + 10 * unit;
      x = Math.max(0, x);
      y = Math.max(16 * unit, y);
      ctx.fillStyle = color;
      ctx.fillRect(x, y - 16 * unit, w, 16 * unit);
      ctx.fillStyle = "#0a0d13";
      ctx.fillText(text, x + 5 * unit, y - 4 * unit);
    };
    // Far boxes first so near ones draw on top; the selection last.
    const ordered = [...projected].sort((a, b) => (a.box.id === s.selectedId ? 1 : b.box.id === s.selectedId ? -1 : b.depth - a.depth));
    const isolated = s.view.isolate && !!s.selectedTrack;
    for (const p of ordered) {
      const state = states.get(p.box.id);
      const sel = p.box.id === s.selectedId;
      const mark = editState(s, p.box);
      if (isolated && !sel && p.box.track_id !== s.selectedTrack) {
        ctx.globalAlpha = FADED.opacity;
        drawEdges(p.edges, FADED.color, FADED.width);
        ctx.globalAlpha = 1;
        continue;
      }
      const color = boxColor(p.box, state, s.view.colorBy, sel, mark);
      const attention = hasAttention(state) && s.view.issueMarkers;
      drawEdges(p.edges, sel ? "rgba(0,0,0,0.6)" : "rgba(0,0,0,0.35)", sel ? 5 : 3.2);
      drawEdges(p.edges, color, sel ? 3 : attention || mark ? 2.2 : 1.4);
      const show = labels && (s.view.labels === "all" || sel || mark === "new" || mark === "edited" || (s.view.labels === "issues" && attention));
      if (show) tag(boxLabelText(p.box, lang, mark), p.bbox[0], p.bbox[1], color);
    }
    if (s.view.issueMarkers && !isolated) {
      for (const issue of s.data.issues) {
        if (!issue.candidate_box || issue.status !== "pending") continue;
        drawEdges(projectBoxEdges(P, T, issue.candidate_box as Box), issue.category === "problem" ? ROLE_COLORS.candidate : "#8a6a3a", 1.8, [8, 5]);
      }
    }
    if (s.preview && s.view.ghosts && previewEdges.length) {
      drawEdges(previewEdges, "rgba(0,0,0,0.45)", 4.4, [10, 6]);
      drawEdges(previewEdges, ROLE_COLORS.suggestion, 2.6, [10, 6]);
    }
    if (!isolated) for (const p of s.proposals[s.frame] || []) drawEdges(projectBoxEdges(P, T, p), ROLE_COLORS.proposal, 1.8, [6, 5]);
  }, [projected, cloud, states, s.selectedId, s.selectedTrack, s.view, s.data.points, s.data.issues, s.preview, s.proposals, s.frame, s.drafts, s.trackEdits, instances, labels, view.k, cal, W, H, lang, previewEdges, selected]); // eslint-disable-line react-hooks/exhaustive-deps

  const toImage = (clientX: number, clientY: number) => {
    const r = stage.current!.getBoundingClientRect();
    return [(clientX - r.left - view.x) / view.k, (clientY - r.top - view.y) / view.k];
  };

  const zoomTo = (bbox: number[] | null) => {
    const el = stage.current;
    if (!el || !bbox) return fit();
    const w = Math.max(160, bbox[2] - bbox[0]) * 1.8, h = Math.max(120, bbox[3] - bbox[1]) * 1.8;
    const k = Math.min(el.clientWidth / w, el.clientHeight / h, 4);
    const cx = (bbox[0] + bbox[2]) / 2, cy = (bbox[1] + bbox[3]) / 2;
    setViewT({ k, x: el.clientWidth / 2 - cx * k, y: el.clientHeight / 2 - cy * k });
  };

  // Follow focus requests (case navigation) issued after this panel mounted.
  const handledFocus = useRef(s.focusTick);
  useEffect(() => {
    if (s.focusTick === handledFocus.current) return;
    handledFocus.current = s.focusTick;
    const hit = projected.find((p) => p.box.id === s.selectedId);
    if (hit) zoomTo(hit.bbox);
    else if (previewEdges.length) zoomTo(bboxOf(previewEdges));
  }, [s.focusTick]); // eslint-disable-line react-hooks/exhaustive-deps

  const onWheel = (e: React.WheelEvent) => {
    const r = stage.current!.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const k = Math.max(0.08, Math.min(12, view.k * Math.exp(-e.deltaY * 0.0015)));
    setViewT({ k, x: mx - ((mx - view.x) / view.k) * k, y: my - ((my - view.y) / view.k) * k });
  };

  const onDown = (e: React.PointerEvent) => {
    (e.target as Element).setPointerCapture(e.pointerId);
    drag.current = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y, moved: false };
  };
  const onMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const dx = e.clientX - d.x, dy = e.clientY - d.y;
    if (Math.hypot(dx, dy) > 3) d.moved = true;
    if (d.moved) setViewT((v) => ({ ...v, x: d.vx + dx, y: d.vy + dy }));
  };
  const onUp = (e: React.PointerEvent) => {
    const d = drag.current;
    drag.current = null;
    if (!d || d.moved) return;
    const [u, v] = toImage(e.clientX, e.clientY);
    const hits = projected.filter((p) => u >= p.bbox[0] && u <= p.bbox[2] && v >= p.bbox[1] && v <= p.bbox[3]);
    hits.sort((a, b) => (a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1]) - (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]));
    select(hits[0]?.box.id ?? null);
  };

  const delta = s.timeline[s.frame]?.camera?.rgb?.delta_ms;
  const selectedBBox = projected.find((p) => p.box.id === s.selectedId)?.bbox ?? null;
  const previewBBox = previewEdges.length ? bboxOf(previewEdges) : null;
  const actions = trackActionState(s);
  const stageW = stage.current?.clientWidth ?? 0;

  return (
    <div className="viewport">
      <div ref={stage} className={`camera-stage ${drag.current?.moved ? "dragging" : ""}`} onWheel={onWheel} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onDoubleClick={() => zoomTo(selectedBBox ?? previewBBox)}>
        <div className="camera-content" style={{ width: W, height: H, transform: `translate(${view.x}px, ${view.y}px) scale(${view.k})` }}>
          <canvas ref={photo} style={{ width: W, height: H }} />
          {masksOn && sid && s.session?.review ? <img src={api.instancesPng(sid, s.frame)} width={W} height={H} alt="" draggable={false} onError={(e) => ((e.target as HTMLImageElement).style.display = "none")} onLoad={(e) => ((e.target as HTMLImageElement).style.display = "")} /> : null}
          <canvas ref={canvas} style={{ width: W, height: H }} />
        </div>
        {selectedBBox ? (
          <div className="cam-actions" style={{ left: Math.max(4, Math.min(stageW - 62, view.x + selectedBBox[2] * view.k + 6)), top: Math.max(4, view.y + selectedBBox[1] * view.k) }}
            onPointerDown={(e) => e.stopPropagation()} onPointerUp={(e) => e.stopPropagation()} onDoubleClick={(e) => e.stopPropagation()}>
            <button className="box-act confirm" disabled={!actions.canConfirm || s.busy} title={t("act.confirmTip")} onClick={() => void confirmTrack()}>✓</button>
            <button className="box-act revert" disabled={!actions.canRevert || s.busy} title={t("act.revertTip")} onClick={() => void revertTrack()}>✗</button>
          </div>
        ) : null}
      </div>
      {!available ? <div className="empty" style={{ position: "absolute", inset: 0 }}>{t("cam.noImage")}</div> : null}
      <div className="overlay-tools">
        <div className="glass">
          <button className={`btn sm ${s.view.masks ? "on" : ""}`} title={t("cam.masksTip")} onClick={() => setView({ masks: !s.view.masks })}><Layers size={13} /> {t("cam.masks")}</button>
          <button className={`btn sm ${s.view.cameraPoints ? "on" : ""}`} title={t("cam.pointsTip")} onClick={() => setView({ cameraPoints: !s.view.cameraPoints })}><ScanEye size={13} /> {t("cam.points")}</button>
          <button className={`btn sm icon ${labels ? "on" : ""}`} title={t("cam.labels")} onClick={() => setLabels(!labels)}><Tag size={13} /></button>
        </div>
        <div className="glass">
          <button className="btn sm icon" title={t("cam.fit")} onClick={fit}><Maximize size={13} /></button>
          <button className="btn sm icon" title={t("cam.zoomSel")} onClick={() => zoomTo(selectedBBox ?? previewBBox)} disabled={!selectedBBox && !previewBBox}><Crosshair size={13} /></button>
        </div>
      </div>
      {s.view.cameraPoints ? <div className="overlay-legend"><PointLegend compact /></div> : null}
      <div className="overlay-info mono">
        <span>rgb · {W}×{H}</span>
        {delta != null ? <span>Δt {delta.toFixed(1)} ms</span> : null}
        <span>{Math.round(view.k * 100)}%</span>
      </div>
    </div>
  );
}
