import { useEffect, useMemo, useState } from "react";
import {
  Anchor, Check, CheckCheck, CircleSlash, GitMerge, Loader2, Move, PenLine, Plus, Ruler, Save, Spline, Trash2, Undo2,
} from "lucide-react";
import { api } from "../lib/api";
import { deg, dist2, rad, wrapAngle } from "../lib/geometry";
import { CATEGORY_COLORS, CLASS_ORDER, className, classColor, fixed, issueExplain, issueName, pct, reasonText, stageName } from "../lib/labels";
import type { EvalResult, TrackDetail as Detail } from "../lib/types";
import {
  addBox, apply, canEdit, currentBoxes, decideObject, deleteBox, editState, openCase, pinTrack, revertTrack, saveTrack, setFrame, setMode, setStatic,
  setTrackEdit, trackActionState, unifySize, updateBox, useI18n, useStudio, withLabel,
} from "../store";
import NumField from "../components/NumField";
import { HeadingSpark, StaticFill, TrackStrip } from "../components/TrackCharts";
import { MotionIcon } from "./TrackList";
import { pose, worldQuatToYaw, worldToLidar } from "../lib/geometry";

function Section({ title, hint, children }: { title: string; hint?: string; children: React.ReactNode }) {
  return (
    <div className="section">
      <h4>{title}{hint ? <span className="faint" style={{ textTransform: "none", letterSpacing: 0 }}> · {hint}</span> : null}</h4>
      {children}
    </div>
  );
}

function FrameChips({ frames }: { frames: number[] }) {
  const runs = useMemo(() => {
    const out: [number, number][] = [];
    for (const f of [...frames].sort((a, b) => a - b)) {
      const last = out[out.length - 1];
      if (last && f <= last[1] + 1) last[1] = f;
      else out.push([f, f]);
    }
    return out;
  }, [frames]);
  return (
    <div className="row chips">
      {runs.slice(0, 8).map(([a, b]) => (
        <button key={a} className="chip click mono" onClick={() => setFrame(a)}>{a === b ? a + 1 : `${a + 1}–${b + 1}`}</button>
      ))}
      {runs.length > 8 ? <span className="faint">+{runs.length - 8}</span> : null}
    </div>
  );
}

/** Problems of the track: LiDAR checks and camera findings, each with where it happens. */
function Problems({ detail }: { detail: Detail }) {
  const { t, lang } = useI18n();
  const camera = useMemo(() => {
    const byType = new Map<string, { frames: number[]; open: number }>();
    for (const i of detail.issues) {
      if (i.category !== "problem") continue;
      const g = byType.get(i.type) ?? { frames: [], open: 0 };
      g.frames.push(i.frame);
      if (i.status === "pending") g.open += 1;
      byType.set(i.type, g);
    }
    return [...byType.entries()];
  }, [detail]);
  const status = (open: boolean) => <span className={`edit-mark ${open ? "edited" : "resolved"}`}>{t(open ? "issue.pending" : "issue.resolved")}</span>;
  if (!detail.checks.length && (!camera.length || !detail.camera_checks)) {
    return <div className="muted">{detail.camera_checks ? t("dt.noProblems") : t("dt.noProblemsStatic")}</div>;
  }
  return (
    <div className="col" style={{ gap: 8 }}>
      {detail.checks.map((c) => (
        <div key={c.id} className="card issue" style={{ borderLeftColor: c.status === "pending" ? CATEGORY_COLORS.lidar : CATEGORY_COLORS.decided }}>
          <h5><span style={{ color: CATEGORY_COLORS.lidar }}>{issueName(c.rule, lang)}</span><span className="grow" />{status(c.status === "pending")}</h5>
          <p>{issueExplain(c.rule, lang)}{c.merge_into ? <> <b>→ {c.merge_into}</b></> : null}</p>
          <FrameChips frames={c.frames} />
        </div>
      ))}
      {detail.camera_checks ? camera.map(([type, g]) => (
        <div key={type} className="card issue" style={{ borderLeftColor: g.open ? CATEGORY_COLORS.problem : CATEGORY_COLORS.decided }}>
          <h5><span style={{ color: CATEGORY_COLORS.problem }}>{issueName(type, lang)}</span><span className="faint"> ×{g.frames.length}</span><span className="grow" />{status(g.open > 0)}</h5>
          <p>{issueExplain(type, lang)}</p>
          <FrameChips frames={g.frames} />
        </div>
      )) : <div className="hint-box">{t("dt.cameraOff")}</div>}
    </div>
  );
}

/** Camera evidence for the shown frame, and a live recheck of an edited box. */
function CameraEvidence({ tid }: { tid: string }) {
  const s = useStudio();
  const { t, lang } = useI18n();
  const [big, setBig] = useState(false);
  const [check, setCheck] = useState<{ key: string; result: EvalResult | null } | null>(null);
  const box = currentBoxes(s).find((b) => b.track_id === tid) ?? null;
  const issue = s.data.issues.find((i) => i.source === "camera" && i.category === "problem" && (i.track_id === tid || (box && i.annotation_id === box.id)));
  const mark = box ? editState(s, box) : null;
  const key = box ? `${s.frame}:${box.center.x.toFixed(3)}:${box.center.y.toFixed(3)}:${box.size.x.toFixed(3)}:${box.size.y.toFixed(3)}:${box.yaw.toFixed(3)}:${box.class_name}` : "";
  const dirty = mark === "edited" || mark === "new";
  useEffect(() => {
    if (!box || !dirty || !s.session?.review || !s.sid) return;
    const timer = window.setTimeout(() => {
      const { _rev, ...draft } = box;
      api.evaluate(s.sid!, s.frame, draft).then((result) => setCheck({ key, result })).catch(() => setCheck({ key, result: null }));
    }, 450);
    return () => window.clearTimeout(timer);
  }, [key, dirty]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!issue && !dirty) return null;
  const r = dirty && check?.key === key ? check.result : null;
  return (
    <div className="card">
      {issue ? (
        <>
          <div className="row"><b style={{ color: CATEGORY_COLORS.problem }}>{issue.issue_types.map((x) => issueName(x, lang)).join(" / ")}</b><span className="grow" /><span className="faint">{t("dt.thisFrame")}</span></div>
          {issue.mask_ratio != null ? <div className="muted" style={{ fontSize: 11.5 }}>{t("m.maskRatio")} {pct(issue.mask_ratio)} · {t("m.coverage")} {pct(issue.coverage)} · {className(issue.camera_class, lang) || "—"} {fixed(issue.camera_score)}</div> : null}
          {issue.reasons?.length ? <div className="muted" style={{ fontSize: 11.5 }}>{issue.reasons.map((x) => reasonText(x, lang)).join("；")}</div> : null}
          <img className="evidence" style={{ marginTop: 6 }} src={api.evidenceUrl(s.sid!, issue.id)} alt="" onClick={() => setBig(true)} loading="lazy" />
          {big ? <div className="modal-backdrop" onClick={() => setBig(false)} style={{ placeItems: "center", paddingTop: 0 }}><img className="lightbox" src={api.evidenceUrl(s.sid!, issue.id, false)} alt="" /></div> : null}
        </>
      ) : null}
      {dirty && s.session?.review ? (
        <div style={{ marginTop: issue ? 8 : 0 }}>
          <div className="muted" style={{ fontSize: 11.5 }}>{t("insp.recheck")}</div>
          {r ? <div style={{ fontSize: 12 }}>{t(r.category === "supported" ? "eval.supported" : r.category === "problem" ? "eval.problem" : "eval.uncertain")} · {t("m.maskRatio")} {pct(r.mask_ratio)} · {t("m.coverage")} {pct(r.coverage)}</div>
            : <div className="muted row"><Loader2 size={12} className="spin" /> {t("insp.rechecking")}</div>}
        </div>
      ) : null}
    </div>
  );
}

/** Frames around the shown one where the track has boxes (for adding / interpolating a box here). */
function neighbours(detail: Detail, frame: number) {
  let before: Detail["boxes"][number] | null = null, after: Detail["boxes"][number] | null = null;
  for (const r of detail.boxes) {
    if (r.frame < frame && (!before || r.frame > before.frame)) before = r;
    if (r.frame > frame && (!after || r.frame < after.frame)) after = r;
  }
  return { before, after };
}

/** One object (track): its problems, everything that can be changed about it, and the final Save / Revert / Done / Ignore. */
export default function TrackDetail() {
  const s = useStudio();
  const { t, lang } = useI18n();
  const a = trackActionState(s);
  const tid = s.selectedTrack;
  const detail = tid && s.trackDetail?.track_id === tid ? s.trackDetail : null;
  const te = tid ? s.trackEdits[tid] : undefined;
  const box = tid ? currentBoxes(s).find((b) => b.track_id === tid) ?? null : null;
  const [range, setRange] = useState<[number, number]>([0, 0]);
  const [target, setTarget] = useState("");
  const [preview, setPreview] = useState<{ tid: string; fill: number | null } | null>(null);
  useEffect(() => {
    if (detail) setRange([detail.first, detail.last]);
  }, [detail?.track_id, detail?.first, detail?.last]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { setTarget(""); }, [tid]);

  const obj = a.object;
  const motion = te?.motion ? (te.motion.static ? "static" : "moving") : box?.motion_state === "static" ? "static" : obj?.motion ?? detail?.motion ?? "uncertain";
  const isStatic = motion === "static";
  // How many frames a static object would be filled into (read-only preview, before any change).
  useEffect(() => {
    if (!tid || !s.sid || !obj || obj.motion !== "static" || te?.motion) return;
    let live = true;
    setPreview({ tid, fill: null });
    api.pin(s.sid, tid).then((pin) => api.staticSpan(s.sid!, tid, { w: pin.w, q: pin.q, size: pin.size }))
      .then((r) => live && setPreview({ tid, fill: r.fill.length })).catch(() => live && setPreview({ tid, fill: -1 }));
    return () => {
      live = false;
    };
  }, [tid, obj?.motion, !!te?.motion]); // eslint-disable-line react-hooks/exhaustive-deps

  const missing = a.missing ?? (!tid && s.activeCase?.kind === "missing" ? s.activeCase : null);
  if (!tid && !missing) return <div className="panel"><div className="empty">{t("dt.empty")}<br /><span className="faint">{t("dt.emptyHint")}</span></div></div>;

  const cls = te?.class_name ?? box?.class_name ?? detail?.class_name ?? missing?.class_name ?? "car";
  const size = te?.size ?? box?.size ?? (detail?.boxes.length ? { x: detail.boxes[0].s[0], y: detail.boxes[0].s[1], z: detail.boxes[0].s[2] } : null);
  const mark = box ? editState(s, box) : a.pending ? "edited" : null;
  const edit = s.mode === "edit";
  const { before, after } = detail && !box ? neighbours(detail, s.frame) : { before: null, after: null };
  const mergeHints = [...new Set([...(detail?.checks ?? []).map((c) => c.merge_into).filter((x): x is string => !!x),
    ...Object.keys((te?.motion?.static && te.motion.overlaps) || {})])].filter((x) => x !== tid).slice(0, 5);
  const setSize = (k: "x" | "y" | "z", v: number) => {
    if (!size || !tid) return;
    const next = { ...size, [k]: Math.max(0.1, v) };
    if (box) updateBox(box.id, { size: next });
    else setTrackEdit(tid, { size: next });
  };
  // A box for this track in the shown frame, carried from the nearest frame on the map (static: its pinned pose).
  const addHere = () => {
    if (!detail || !s.poses || !tid || !canEdit()) return;
    const near = [before, after].filter(Boolean).sort((x, y) => Math.abs(x!.frame - s.frame) - Math.abs(y!.frame - s.frame))[0];
    if (!near?.w || !near.q) return;
    const T = pose(s.poses, s.frame);
    addBox({
      id: `${tid}-studio-${String(s.frame).padStart(6, "0")}`, class_name: cls, score: 1, center: worldToLidar(T, near.w), size: size ?? { x: near.s[0], y: near.s[1], z: near.s[2] },
      yaw: worldQuatToYaw(T, near.q), roll: 0, pitch: 0, track_id: tid, source_model: "manual", source_stage: "manual",
    });
  };
  const interpolate = () => before && after && tid && void apply(withLabel("label.interp", { id: tid, a: before.frame + 1, b: after.frame + 1 },
    { kind: "interpolate", track_ops: [{ op: "interpolate", track_id: tid, from: before.frame, to: after.frame }] }));

  return (
    <div className="panel detail">
      <div className="panel-body">
        <div className="section">
          <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
            <span style={{ width: 10, height: 10, borderRadius: 3, background: classColor(cls) }} />
            <b className="mono" style={{ fontSize: 13 }}>{tid ?? missing?.group_id}</b>
            <span className="chip">{className(cls, lang)}</span>
            <span className="chip"><MotionIcon motion={tid ? motion : "missing"} /> {tid ? t(`motion.${motion}`) : t("tl.missedObject")}{obj && !te?.motion ? ` · ${t(obj.motion_source === "manual" ? "dt.manual" : "dt.auto")}` : ""}</span>
            {mark === "new" || mark === "edited" ? <span className={`edit-mark ${mark}`}>{t(mark === "new" ? "insp.new" : "insp.unsaved")}</span> : null}
            {obj?.status === "resolved" || missing?.status === "done" ? <span className="edit-mark resolved"><CheckCheck size={11} /> {t("act.caseDone")}</span> : null}
          </div>
          {box ? (
            <div className="row" style={{ flexWrap: "wrap", gap: 4, marginTop: 6 }}>
              <span className="chip">{stageName(box.tracking?.origin ?? box.source_stage ?? "", lang)}</span>
              <span className="chip mono">{dist2(box).toFixed(1)} m</span>
              {detail ? <span className="chip mono">{t("tr.span", { a: detail.first + 1, b: detail.last + 1, n: detail.count })}</span> : null}
            </div>
          ) : null}
          {!edit ? (
            <div className="hint-box row" style={{ marginTop: 8 }}>
              <span className="grow">{t("dt.viewHint")}</span>
              <button className="btn sm" onClick={() => setMode("edit")}><PenLine size={12} /> {t("mode.edit")}</button>
            </div>
          ) : null}
        </div>

        <Section title={t("dt.problems")}>
          {detail ? <Problems detail={detail} /> : missing ? <p className="muted" style={{ margin: 0 }}>{issueExplain("missing_3d_candidate", lang)}</p> : null}
          {missing && !tid && edit ? <button className="btn sm primary" style={{ marginTop: 6 }} onClick={() => void openCase(missing)}><Plus size={12} /> {t("dt.addMissing")}</button> : null}
          {tid ? <CameraEvidence tid={tid} /> : null}
        </Section>

        {tid ? (
          <>
            <Section title={t("tr.rowClass")} hint={t("dt.everyFrame")}>
              <div className="row chips">
                {CLASS_ORDER.map((c) => (
                  <button key={c} disabled={!edit} className={`chip click ${cls === c ? "on" : ""}`} onClick={() => c !== cls && setTrackEdit(tid, { class_name: c })}>
                    <span className="sw" style={{ background: classColor(c) }} /> {className(c, lang)}
                  </button>
                ))}
              </div>
            </Section>

            <Section title={t("dt.size")} hint={t("dt.everyFrame")}>
              {size ? (
                <div className="num-grid">
                  <NumField label="L" value={size.x} step={0.02} disabled={!edit} onChange={(v) => setSize("x", v)} />
                  <NumField label="W" value={size.y} step={0.02} disabled={!edit} onChange={(v) => setSize("y", v)} />
                  <NumField label="H" value={size.z} step={0.02} disabled={!edit} onChange={(v) => setSize("z", v)} />
                </div>
              ) : null}
              <button className="btn sm" style={{ marginTop: 6 }} disabled={!edit || !detail} title={t("tr.unifyTip")} onClick={() => unifySize(tid)}><Ruler size={12} /> {t("tr.unify")}</button>
            </Section>

            <Section title={t("dt.motion")}>
              <div className="row">
                <span className="seg">
                  <button disabled={!edit} className={!isStatic ? "on" : ""} title={t("tr.dynamicTip")} onClick={() => isStatic && setStatic(tid, false)}><Move size={12} /> {t("motion.moving")}</button>
                  <button disabled={!edit} className={isStatic ? "on" : ""} title={t("tr.staticTip")} onClick={() => !isStatic && setStatic(tid, true)}><Anchor size={12} /> {t("motion.static")}</button>
                </span>
                {obj?.motion === "static" && !te?.motion ? (
                  <button className="btn sm primary" disabled={!edit} title={t("dt.pinTip")} onClick={() => void pinTrack(tid)}>
                    <Anchor size={12} /> {preview?.tid === tid && preview.fill != null && preview.fill >= 0 ? t("dt.pinN", { n: preview.fill }) : t("dt.pin")}
                  </button>
                ) : null}
              </div>
              <span className="hint">{t(isStatic ? "dt.staticHint" : "dt.movingHint")}</span>
              <StaticFill tid={tid} />
            </Section>

            <Section title={t("dt.pose")} hint={t(isStatic ? "dt.poseAll" : "dt.poseFrame")}>
              {box ? (
                <div className="num-grid">
                  <NumField label="X" value={box.center.x} step={0.02} disabled={!edit} onChange={(v) => updateBox(box.id, (b) => ({ center: { ...b.center, x: v } }))} />
                  <NumField label="Y" value={box.center.y} step={0.02} disabled={!edit} onChange={(v) => updateBox(box.id, (b) => ({ center: { ...b.center, y: v } }))} />
                  <NumField label="Z" value={box.center.z} step={0.02} disabled={!edit} onChange={(v) => updateBox(box.id, (b) => ({ center: { ...b.center, z: v } }))} />
                  <NumField label="Yaw" suffix="°" value={deg(box.yaw)} step={0.5} disabled={!edit} onChange={(v) => updateBox(box.id, { yaw: wrapAngle(rad(v)) })} />
                  <NumField label="Pit" suffix="°" value={deg(box.pitch || 0)} step={0.2} disabled={!edit} onChange={(v) => updateBox(box.id, { pitch: rad(v) })} />
                  <NumField label="Rol" suffix="°" value={deg(box.roll || 0)} step={0.2} disabled={!edit} onChange={(v) => updateBox(box.id, { roll: rad(v) })} />
                </div>
              ) : <div className="muted">{t("tr.notInFrame")}</div>}
            </Section>

            {detail ? (
              <Section title={t("tr.rowRange")}>
                <span className="mono" style={{ fontSize: 11.5 }}>
                  {t("tr.span", { a: detail.first + 1, b: detail.last + 1, n: detail.count })}
                  {detail.last - detail.first + 1 - detail.count > 0 ? <span style={{ color: CATEGORY_COLORS.missing }}> · {t("tr.gaps", { n: detail.last - detail.first + 1 - detail.count })}</span> : null}
                </span>
                <TrackStrip detail={detail} frame={s.frame} range={range} fill={te?.motion?.static ? te.motion.fill : undefined} />
                <div className="geo-label">{t("tr.geoHeading")}</div>
                <HeadingSpark detail={detail} frame={s.frame} />
              </Section>
            ) : null}

            <Section title={t("dt.actions")}>
              <div className="row chips">
                {box ? <button className="btn sm" disabled={!edit} onClick={() => deleteBox(box.id)}><Trash2 size={12} /> {t("dt.deleteHere")}</button> : null}
                {!box && detail ? <button className="btn sm" disabled={!edit || (!before && !after)} title={t("dt.addHereTip")} onClick={addHere}><Plus size={12} /> {t("dt.addHere")}</button> : null}
                {!box && before && after ? (
                  <button className="btn sm" disabled={!edit} title={t("tr.interpTip")} onClick={interpolate}><Spline size={12} /> {t("dt.interpolateGap", { a: before.frame + 1, b: after.frame + 1 })}</button>
                ) : null}
                {detail ? (
                  <button className="btn sm danger" disabled={!edit} onClick={() => window.confirm(t("confirm.deleteTrack", { id: tid })) && void apply(withLabel("label.deleteTrack", { id: tid }, { kind: "delete_track", track_ops: [{ op: "delete", track_id: tid }], resolve_tracks: [tid] }))}>
                    <Trash2 size={12} /> {t("dt.deleteTrack")}
                  </button>
                ) : null}
              </div>
              {detail ? (
                <>
                  <div className="geo-label" style={{ marginTop: 8 }}>{t("tr.rowMerge")}</div>
                  {mergeHints.length ? <div className="row chips">{mergeHints.map((m) => <button key={m} className={`chip click mono ${target === m ? "on" : ""}`} onClick={() => setTarget(m)}>{m}</button>)}</div> : null}
                  <div className="row" style={{ flexWrap: "nowrap" }}>
                    <input className="input mono grow" disabled={!edit} placeholder={t("tr.mergePlaceholder")} value={target} onChange={(e) => setTarget(e.target.value)} onKeyDown={(e) => e.stopPropagation()} />
                    <button className="btn sm" disabled={!edit || !target.trim() || target.trim() === tid} title={t("tr.mergeTip")}
                      onClick={() => void apply(withLabel("label.merge", { id: tid, target: target.trim() }, { kind: "merge_track", track_ops: [{ op: "relabel", track_id: tid, new_track_id: target.trim(), interpolate_gap: true }] }))}>
                      <GitMerge size={12} /> {t("tr.merge")}
                    </button>
                  </div>
                  <details style={{ marginTop: 8 }}>
                    <summary className="muted" style={{ cursor: "pointer" }}>{t("dt.rangeOps")}</summary>
                    <div className="row" style={{ marginTop: 6 }}>
                      <input className="input mono" style={{ width: 62 }} type="number" value={range[0] + 1} onChange={(e) => setRange([Number(e.target.value) - 1, range[1]])} onKeyDown={(e) => e.stopPropagation()} />
                      <span className="faint">–</span>
                      <input className="input mono" style={{ width: 62 }} type="number" value={range[1] + 1} onChange={(e) => setRange([range[0], Number(e.target.value) - 1])} onKeyDown={(e) => e.stopPropagation()} />
                      <button className="btn sm ghost" onClick={() => setRange([s.frame, range[1]])}>{t("tr.start")}</button>
                      <button className="btn sm ghost" onClick={() => setRange([range[0], s.frame])}>{t("tr.end")}</button>
                    </div>
                    <div className="row chips" style={{ marginTop: 6 }}>
                      <button className="btn sm" disabled={!edit} title={t("tr.interpTip")} onClick={() => void apply(withLabel("label.interp", { id: tid, a: range[0] + 1, b: range[1] + 1 }, { kind: "interpolate", track_ops: [{ op: "interpolate", track_id: tid, from: range[0], to: range[1] }] }))}><Spline size={12} /> {t("tr.interp")}</button>
                      <button className="btn sm danger" disabled={!edit} onClick={() => window.confirm(t("tr.confirmDelete", { id: tid, a: range[0] + 1, b: range[1] + 1 })) && void apply(withLabel("label.deleteRange", { id: tid, a: range[0] + 1, b: range[1] + 1 }, { kind: "delete_track", track_ops: [{ op: "delete", track_id: tid, range }] }))}><Trash2 size={12} /> {t("tr.deleteRange")}</button>
                    </div>
                  </details>
                </>
              ) : null}
            </Section>

            {box ? (
              <details className="section">
                <summary className="muted" style={{ cursor: "pointer" }}>{t("prov.title")}</summary>
                <dl className="kv" style={{ marginTop: 8 }}>
                  <dt>{t("prov.model")}</dt><dd>{box.detection?.model_id ?? box.source_model ?? "—"}</dd>
                  <dt>{t("prov.origClass")}</dt><dd>{box.detection?.original_class ?? "—"}</dd>
                  <dt>{t("prov.origScore")}</dt><dd>{fixed(box.detection?.original_score)}</dd>
                  <dt>{t("prov.origin")}</dt><dd>{box.tracking?.origin ?? "—"}</dd>
                  <dt>{t("prov.support")}</dt><dd>{box.tracking?.point_support?.points ?? "—"}</dd>
                  <dt>Box id</dt><dd className="ellipsis">{box.id}</dd>
                </dl>
              </details>
            ) : null}
          </>
        ) : null}
      </div>

      <div className="detail-actions">
        <button className={`btn sm ${a.canSave ? "primary" : ""}`} disabled={!a.canSave} title={t("dt.saveTip")} onClick={() => void saveTrack()}>
          {a.pending ? <><Save size={13} /> {t("act.save")}</> : <><Check size={13} /> {t("top.saved")}</>}
        </button>
        <button className="btn sm" disabled={!a.canRevert} title={t("act.revertTip")} onClick={() => void revertTrack()}><Undo2 size={13} /> {t("act.revert")}</button>
        <span className="grow" />
        <button className={`btn sm resolve ${a.doneReady ? "ready" : ""}`} disabled={!a.canDecide} title={t(a.doneReady ? "act.resolveReadyTip" : "act.resolveTip")} onClick={() => void decideObject("resolved")}>
          <CheckCheck size={13} /> {a.open ? t("act.resolve") : obj?.status === "resolved" || missing?.status === "done" ? t("act.caseDone") : t("dt.clean")}
        </button>
        <button className="btn sm" disabled={!a.canDecide} title={t("dt.ignoreTip")} onClick={() => void decideObject("ignored")}><CircleSlash size={13} /> {t("act.ignore")}</button>
      </div>
    </div>
  );
}
