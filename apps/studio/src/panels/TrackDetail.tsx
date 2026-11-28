import { useEffect, useMemo, useState } from "react";
import { Anchor, Check, GitMerge, Loader2, Move, Plus, Save, Undo2 } from "lucide-react";
import { api } from "../lib/api";
import { deg, rad, wrapAngle } from "../lib/geometry";
import { CATEGORY_COLORS, CLASS_ORDER, className, classColor, fixed, issueName, pct } from "../lib/labels";
import type { EvalResult, TrackDetail as Detail } from "../lib/types";
import {
  apply, currentBoxes, editState, openCase, pinTrack, revertTrack, saveTrack, setFrame, setStatic, setTrackEdit, trackActionState, updateBox,
  useI18n, useStudio, withLabel,
} from "../store";
import NumField from "../components/NumField";
import { StaticFill, TrackStrip } from "../components/TrackCharts";

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="od-section">
      <h5>{title}</h5>
      <div className="od-body">{children}</div>
    </div>
  );
}

/** A pose field without a value (no box of the track in the shown frame). */
function Blank({ label }: { label: string }) {
  return <div className="num disabled"><label>{label}</label><input value="—" disabled readOnly /></div>;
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
  if (!detail.checks.length && (!camera.length || !detail.camera_checks)) return <span className="chip">{t("dt.noProblems")}</span>;
  return (
    <div className="col" style={{ gap: 6 }}>
      {detail.checks.map((c) => (
        <div key={c.id} className="card issue" style={{ borderLeftColor: c.status === "pending" ? CATEGORY_COLORS.lidar : CATEGORY_COLORS.decided }}>
          <h5><span style={{ color: CATEGORY_COLORS.lidar }}>{issueName(c.rule, lang)}</span>{c.merge_into ? <span className="mono">→ {c.merge_into}</span> : null}<span className="grow" />{status(c.status === "pending")}</h5>
          <FrameChips frames={c.frames} />
        </div>
      ))}
      {detail.camera_checks ? camera.map(([type, g]) => (
        <div key={type} className="card issue" style={{ borderLeftColor: g.open ? CATEGORY_COLORS.problem : CATEGORY_COLORS.decided }}>
          <h5><span style={{ color: CATEGORY_COLORS.problem }}>{issueName(type, lang)}</span><span className="faint"> ×{g.frames.length}</span><span className="grow" />{status(g.open > 0)}</h5>
          <FrameChips frames={g.frames} />
        </div>
      )) : null}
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

/**
 * The open object, shown under its row in the track list: range, problems, motion, class,
 * 9-DoF pose and track operations, then Save / Revert while it has changes.
 */
export default function ObjectDetail() {
  const s = useStudio();
  const { t, lang } = useI18n();
  const a = trackActionState(s);
  const tid = s.selectedTrack;
  const detail = tid && s.trackDetail?.track_id === tid ? s.trackDetail : null;
  const te = tid ? s.trackEdits[tid] : undefined;
  const box = tid ? currentBoxes(s).find((b) => b.track_id === tid) ?? null : null;
  const [target, setTarget] = useState("");
  const [preview, setPreview] = useState<{ tid: string; fill: number | null } | null>(null);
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
  const edit = s.mode === "edit";
  if (!tid) {
    return missing ? (
      <div className="obj-detail">
        <Section title={t("dt.problems")}>
          <div className="row chips">
            <span className="chip">{issueName("missing_3d_candidate", lang)}</span>
            {edit ? <button className="btn sm primary" onClick={() => void openCase(missing)}><Plus size={12} /> {t("dt.addMissing")}</button> : null}
          </div>
        </Section>
      </div>
    ) : null;
  }

  const cls = te?.class_name ?? box?.class_name ?? detail?.class_name ?? "car";
  const size = te?.size ?? box?.size ?? (detail?.boxes.length ? { x: detail.boxes[0].s[0], y: detail.boxes[0].s[1], z: detail.boxes[0].s[2] } : null);
  const mergeHints = [...new Set([...(detail?.checks ?? []).map((c) => c.merge_into).filter((x): x is string => !!x),
    ...Object.keys((te?.motion?.static && te.motion.overlaps) || {})])].filter((x) => x !== tid).slice(0, 8);
  const setSize = (k: "x" | "y" | "z", v: number) => {
    if (!size) return;
    const next = { ...size, [k]: Math.max(0.1, v) };
    if (box) updateBox(box.id, { size: next });
    else setTrackEdit(tid, { size: next });
  };
  const merge = () => {
    const into = target.trim();
    if (!into || into === tid) return;
    void apply(withLabel("label.merge", { id: tid, target: into }, { kind: "merge_track", track_ops: [{ op: "relabel", track_id: tid, new_track_id: into, interpolate_gap: true }] }));
  };

  return (
    <div className="obj-detail">
      <Section title={t("tr.rowRange")}>
        {detail ? <TrackStrip detail={detail} frame={s.frame} fill={te?.motion?.static ? te.motion.fill : undefined} /> : <Loader2 size={14} className="spin" />}
      </Section>

      <Section title={t("dt.problems")}>
        {detail ? <Problems detail={detail} /> : null}
        <CameraEvidence tid={tid} />
      </Section>

      <Section title={t("dt.motion")}>
        <div className="row">
          <span className="seg">
            <button disabled={!edit} className={!isStatic ? "on" : ""} onClick={() => isStatic && setStatic(tid, false)}><Move size={12} /> {t("motion.moving")}</button>
            <button disabled={!edit} className={isStatic ? "on" : ""} onClick={() => !isStatic && setStatic(tid, true)}><Anchor size={12} /> {t("motion.static")}</button>
          </span>
          {obj?.motion === "static" && !te?.motion ? (
            <button className="btn sm primary" disabled={!edit} onClick={() => void pinTrack(tid)}>
              <Anchor size={12} /> {preview?.tid === tid && preview.fill != null && preview.fill >= 0 ? t("dt.pinN", { n: preview.fill }) : t("dt.pin")}
            </button>
          ) : null}
        </div>
        <StaticFill tid={tid} />
      </Section>

      <Section title={t("tr.rowClass")}>
        <div className="row chips">
          {CLASS_ORDER.map((c) => (
            <button key={c} disabled={!edit} className={`chip click ${cls === c ? "on" : ""}`} onClick={() => c !== cls && setTrackEdit(tid, { class_name: c })}>
              <span className="sw" style={{ background: classColor(c) }} /> {className(c, lang)}
            </button>
          ))}
        </div>
      </Section>

      <Section title={t("dt.pose9")}>
        <div className="pose-rows">
          <span className="pose-label">{t("dt.size")}</span>
          {size ? (
            <>
              <NumField label="L" value={size.x} step={0.02} disabled={!edit} onChange={(v) => setSize("x", v)} />
              <NumField label="W" value={size.y} step={0.02} disabled={!edit} onChange={(v) => setSize("y", v)} />
              <NumField label="H" value={size.z} step={0.02} disabled={!edit} onChange={(v) => setSize("z", v)} />
            </>
          ) : <><Blank label="L" /><Blank label="W" /><Blank label="H" /></>}
          <span className="pose-label">{t("dt.position")}</span>
          {box ? (
            <>
              <NumField label="X" value={box.center.x} step={0.02} disabled={!edit} onChange={(v) => updateBox(box.id, (b) => ({ center: { ...b.center, x: v } }))} />
              <NumField label="Y" value={box.center.y} step={0.02} disabled={!edit} onChange={(v) => updateBox(box.id, (b) => ({ center: { ...b.center, y: v } }))} />
              <NumField label="Z" value={box.center.z} step={0.02} disabled={!edit} onChange={(v) => updateBox(box.id, (b) => ({ center: { ...b.center, z: v } }))} />
            </>
          ) : <><Blank label="X" /><Blank label="Y" /><Blank label="Z" /></>}
          <span className="pose-label">{t("dt.heading")}</span>
          {box ? (
            <>
              <NumField label="Y" suffix="°" value={deg(box.yaw)} step={0.5} disabled={!edit} onChange={(v) => updateBox(box.id, { yaw: wrapAngle(rad(v)) })} />
              <NumField label="P" suffix="°" value={deg(box.pitch || 0)} step={0.2} disabled={!edit} onChange={(v) => updateBox(box.id, { pitch: rad(v) })} />
              <NumField label="R" suffix="°" value={deg(box.roll || 0)} step={0.2} disabled={!edit} onChange={(v) => updateBox(box.id, { roll: rad(v) })} />
            </>
          ) : <><Blank label="Y" /><Blank label="P" /><Blank label="R" /></>}
        </div>
      </Section>

      <Section title={t("dt.actions")}>
        <div className="row merge-row">
          <span className="pose-label">{t("dt.mergeInto")}</span>
          <input className="input mono grow" disabled={!edit} list={`merge-${tid}`} placeholder="Track ID" value={target}
            onChange={(e) => setTarget(e.target.value)} onKeyDown={(e) => { e.stopPropagation(); if (e.key === "Enter") merge(); }} />
          <datalist id={`merge-${tid}`}>{mergeHints.map((m) => <option key={m} value={m} />)}</datalist>
          <button className="btn sm icon" disabled={!edit || !target.trim() || target.trim() === tid} title={t("tr.merge")} onClick={merge}><GitMerge size={13} /></button>
        </div>
      </Section>

      {edit && (a.canSave || a.canRevert) ? (
        <div className="row od-save">
          <button className={`btn sm ${a.canSave ? "primary" : ""}`} disabled={!a.canSave} title="Ctrl+S" onClick={() => void saveTrack()}>
            {a.pending ? <><Save size={13} /> {t("act.save")}</> : <><Check size={13} /> {t("top.saved")}</>}
          </button>
          <button className="btn sm" disabled={!a.canRevert} onClick={() => void revertTrack()}><Undo2 size={13} /> {t("act.revert")}</button>
        </div>
      ) : null}
    </div>
  );
}
