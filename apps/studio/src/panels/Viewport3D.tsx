import { useEffect, useMemo, useRef, useState } from "react";
import { Box as BoxIcon, Crosshair, Eye, Focus, Move3d, Navigation, Rotate3d, Route, ScanLine, Sparkles, Square } from "lucide-react";
import { LidarScene, type BoxStyle, type ViewMode } from "../three/LidarScene";
import {
  addBox, adoptProposal, beginEdit, confirmTrack, currentBoxes, editState, getState, revertTrack, select, setState, setView, trackActionState, updateBox, useI18n,
  useStudio,
} from "../store";
import { FADED, boxColor, boxLabelHtml, boxStates, hasAttention } from "../lib/boxStyle";
import { ROLE_COLORS, className, classColor } from "../lib/labels";
import { pose, worldQuatToYaw, worldToLidar } from "../lib/geometry";
import type { Box } from "../lib/types";
import DraftBar from "../components/DraftBar";
import PointLegend from "../components/PointLegend";

export default function Viewport3D({ initialMode = "persp" as ViewMode }) {
  const host = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<LidarScene | null>(null);
  const [mode, setMode] = useState<ViewMode>(initialMode);
  const [hover, setHover] = useState<string | null>(null);
  const s = useStudio();
  const { t, lang } = useI18n();
  const gizmo = s.gizmo;
  const setGizmo = (g: typeof gizmo) => setState({ gizmo: g });
  const boxes = currentBoxes(s);
  const selected = boxes.find((b) => b.id === s.selectedId) ?? null;

  useEffect(() => {
    if (!host.current) return;
    const scene = new LidarScene(host.current, {
      onPick: (id, kind) => {
        if (kind === "proposal") {
          const st = getState();
          const p = (st.proposals[st.frame] || []).find((b) => b.id === id);
          if (p) void adoptProposal(p);
          return;
        }
        if (kind === "candidate") return;
        select(id);
      },
      onHover: (id) => setHover(id),
      onTransformStart: () => beginEdit(),
      onTransform: (patch) => {
        const id = getState().selectedId;
        if (id) updateBox(id, patch);
      },
    });
    sceneRef.current = scene;
    scene.setView(initialMode);
    return () => {
      scene.dispose();
      sceneRef.current = null;
    };
  }, [initialMode]);

  useEffect(() => { sceneRef.current?.setPoints(s.data.points); }, [s.data.points]);
  useEffect(() => { sceneRef.current?.setPointStyle(s.view.pointColor, s.view.pointSize); }, [s.view.pointColor, s.view.pointSize]);
  useEffect(() => { sceneRef.current?.setView(mode); }, [mode]);
  useEffect(() => {
    const cal = s.data.calibration;
    sceneRef.current?.setCameraFov(cal?.camera_rgb_lidar_to_camera ?? null, cal?.camera_rgb_intrinsics?.K ?? null, cal?.camera_rgb_intrinsics?.width ?? 1936, cal?.camera_rgb_intrinsics?.height ?? 1216);
  }, [s.data.calibration]);

  const states = useMemo(() => boxStates(boxes, s.data.issues), [boxes, s.data.issues]);
  // While an object is open, every other object is faded (still clickable).
  const isolated = s.view.isolate && !!s.selectedTrack;
  const actions = trackActionState(s);

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    const styled = boxes.map((box) => {
      const state = states.get(box.id);
      const isSel = box.id === s.selectedId;
      const isHover = box.id === hover || box.id === s.hoverId;
      const mark = editState(s, box);
      if (isolated && !isSel && box.track_id !== s.selectedTrack) {
        return { box, style: { ...FADED, label: isHover ? boxLabelHtml(box, lang, mark) : null } as BoxStyle };
      }
      const attention = hasAttention(state) && s.view.issueMarkers;
      const showLabel = s.view.labels === "all" || isSel || isHover || mark === "new" || mark === "edited" || (s.view.labels === "issues" && attention);
      const style: BoxStyle = {
        color: boxColor(box, state, s.view.colorBy, isSel, mark),
        width: isSel ? 3.4 : isHover ? 2.6 : attention || mark ? 2.2 : 1.3,
        opacity: isSel || isHover || attention || mark || s.view.colorBy !== "evidence" ? 1 : 0.8,
        label: showLabel ? boxLabelHtml(box, lang, mark) : null,
        labelClass: attention && !isSel ? "issue" : "",
        actions: isSel ? [
          { text: "✓", kind: "confirm", title: t("act.confirmTip"), disabled: !actions.canConfirm || s.busy, run: () => void confirmTrack() },
          { text: "✗", kind: "revert", title: t("act.revertTip"), disabled: !actions.canRevert || s.busy, run: () => void revertTrack() },
        ] : undefined,
      };
      return { box, style };
    });
    const extras: { box: Box; style: BoxStyle; kind: "proposal" | "candidate" | "preview" }[] = [];
    if (s.view.issueMarkers && !isolated) {
      for (const issue of s.data.issues) {
        if (issue.candidate_box && issue.status === "pending" && issue.category !== "supported") {
          const cb = issue.candidate_box as Box;
          extras.push({ box: { ...cb, id: "cand-" + issue.id } as Box, style: { color: issue.category === "problem" ? ROLE_COLORS.candidate : "#8a6a3a", width: 1.6, dashed: true, label: s.view.labels !== "selected" ? t("box.missing", { cls: className(issue.class_name, lang) }) : null }, kind: "candidate" });
        }
      }
    }
    if (s.view.proposals && !isolated) {
      for (const p of s.proposals[s.frame] || []) {
        extras.push({ box: p, style: { color: ROLE_COLORS.proposal, width: 1.6, dashed: true, label: t("box.proposal", { cls: className(p.class_name, lang), score: p.score?.toFixed(2) ?? "" }) }, kind: "proposal" });
      }
    }
    // A suggestion is only drawn while its card is hovered in the inspector.
    if (s.preview && s.view.ghosts) extras.push({ box: s.preview, kind: "preview", style: { color: ROLE_COLORS.suggestion, width: 2.6, dashed: true } });
    scene.setBoxes(styled, extras);
  }, [boxes, states, s.selectedId, s.selectedTrack, hover, s.hoverId, s.view, s.proposals, s.frame, s.preview, s.data.issues, s.drafts, s.trackEdits, s.busy, actions.canConfirm, actions.canRevert, isolated, lang, t]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    sceneRef.current?.setHighlightBox(selected);
    sceneRef.current?.attach(selected, gizmo);
  }, [selected, gizmo]);

  // Trajectory of the selected track in the current LiDAR frame.
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    const detail = s.trackDetail;
    if (!s.view.trajectory || !detail || !s.poses || detail.track_id !== s.selectedTrack) {
      scene.setTrajectory([], -1, "#fff");
      return;
    }
    const T = pose(s.poses, s.frame);
    const rows = detail.boxes.filter((r) => r.w);
    const pts = rows.map((r) => worldToLidar(T, r.w!));
    scene.setTrajectory(pts, rows.findIndex((r) => r.frame === s.frame), classColor(detail.class_name));
  }, [s.trackDetail, s.poses, s.frame, s.view.trajectory, s.selectedTrack]);

  // Focus requests (case navigation, F key); ignore requests issued before this panel existed.
  const handledFocus = useRef(s.focusTick);
  useEffect(() => {
    if (s.focusTick === handledFocus.current) return;
    handledFocus.current = s.focusTick;
    const target = selected ?? s.preview;
    if (target) sceneRef.current?.focusOn(target.center, Math.max(target.size.x, target.size.y));
    else if (s.trackDetail && s.poses) {
      const row = s.trackDetail.boxes.reduce((a, r) => (Math.abs(r.frame - s.frame) < Math.abs(a.frame - s.frame) ? r : a), s.trackDetail.boxes[0]);
      if (row?.w) sceneRef.current?.focusOn(worldToLidar(pose(s.poses, s.frame), row.w), 8);
    }
  }, [s.focusTick]); // eslint-disable-line react-hooks/exhaustive-deps

  const hovered = boxes.find((b) => b.id === hover);
  const nPoints = s.data.points ? s.data.points.length / 4 : 0;

  const ghostOfTrack = () => {
    // Place a box for the selected track by carrying it from the nearest frame (map-frame motion).
    const detail = s.trackDetail;
    if (!detail || !s.poses || selected) return;
    const near = detail.boxes.reduce((a, r) => (Math.abs(r.frame - s.frame) < Math.abs(a.frame - s.frame) ? r : a), detail.boxes[0]);
    if (!near?.w || !near.q) return;
    const T = pose(s.poses, s.frame);
    const c = worldToLidar(T, near.w);
    const id = `${detail.track_id}-studio-${String(s.frame).padStart(6, "0")}`;
    addBox({ id, class_name: near.class_name, score: 1, center: c, size: { x: near.s[0], y: near.s[1], z: near.s[2] }, yaw: worldQuatToYaw(T, near.q), roll: 0, pitch: 0, track_id: detail.track_id, source_model: "manual", source_stage: "manual" });
  };

  return (
    <div className="viewport" ref={host}>
      <div className="overlay-tools">
        <div className="glass">
          {([["persp", "v3d.persp", Eye], ["top", "v3d.top", Square], ["chase", "v3d.chase", Navigation]] as const).map(([m, key, Icon]) => (
            <button key={m} className={`btn sm ${mode === m ? "on" : ""}`} title={t(key)} onClick={() => setMode(m)}>
              <Icon size={13} /> {t(key)}
            </button>
          ))}
        </div>
        <div className="glass">
          <button className={`btn sm icon ${gizmo === "translate" ? "on" : ""}`} title={t("v3d.move")} onClick={() => setGizmo(gizmo === "translate" ? null : "translate")}><Move3d size={14} /></button>
          <button className={`btn sm icon ${gizmo === "rotate" ? "on" : ""}`} title={t("v3d.rotate")} onClick={() => setGizmo(gizmo === "rotate" ? null : "rotate")}><Rotate3d size={14} /></button>
          <button className="btn sm icon" title={t("v3d.focus")} onClick={() => setState({ focusTick: s.focusTick + 1 })}><Crosshair size={14} /></button>
          {!selected && s.trackDetail ? <button className="btn sm" title={t("v3d.fillTrackTip")} onClick={ghostOfTrack}><BoxIcon size={13} /> {t("v3d.fillTrack")}</button> : null}
        </div>
        <div className="glass">
          <select value={s.view.colorBy} onChange={(e) => setView({ colorBy: e.target.value as never })} title={t("v3d.colorBy")}>
            <option value="evidence">{t("v3d.byEvidence")}</option>
            <option value="class">{t("v3d.byClass")}</option>
            <option value="track">{t("v3d.byTrack")}</option>
          </select>
          <select value={s.view.labels} onChange={(e) => setView({ labels: e.target.value as never })} title={t("v3d.labels")}>
            <option value="selected">{t("v3d.labelsSel")}</option>
            <option value="issues">{t("v3d.labelsIssues")}</option>
            <option value="all">{t("v3d.labelsAll")}</option>
          </select>
        </div>
        <div className="glass">
          <button className={`btn sm icon ${s.view.trajectory ? "on" : ""}`} title={t("v3d.trajectory")} onClick={() => setView({ trajectory: !s.view.trajectory })}><Route size={14} /></button>
          <button className={`btn sm icon ${s.view.issueMarkers ? "on" : ""}`} title={t("v3d.issues")} onClick={() => setView({ issueMarkers: !s.view.issueMarkers })}><ScanLine size={14} /></button>
          <button className={`btn sm icon ${s.view.isolate ? "on" : ""}`} title={t("v3d.isolate")} onClick={() => setView({ isolate: !s.view.isolate })}><Focus size={14} /></button>
          <button className={`btn sm icon ${s.view.ghosts ? "on" : ""}`} title={t("v3d.ghosts")} onClick={() => setView({ ghosts: !s.view.ghosts })}><Sparkles size={14} /></button>
        </div>
      </div>
      <div className="overlay-legend"><PointLegend /></div>
      <div className="overlay-info mono">
        <span>{t("v3d.frame", { i: s.frame + 1 })}</span>
        <span>{t("v3d.points", { n: nPoints.toLocaleString() })}</span>
        <span>{t("v3d.boxes", { n: boxes.length })}</span>
        {hovered ? <span style={{ color: "#d9dee8" }}>{hovered.track_id} · {className(hovered.class_name, lang)} · {Math.hypot(hovered.center.x, hovered.center.y).toFixed(1)} m</span> : null}
        {s.data.loading ? <span className="pulse">{t("common.loading")}</span> : null}
      </div>
      <DraftBar />
    </div>
  );
}
