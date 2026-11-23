import { Fragment, useEffect, useState } from "react";
import { Anchor, Bot, CheckCheck, Cpu, Layers3, Loader2, Play, ScanSearch, X } from "lucide-react";
import { api } from "../lib/api";
import { CATEGORY_COLORS, className, classColor, fixed } from "../lib/labels";
import type { EvalResult, Job, ModelProfile } from "../lib/types";
import { adoptProposal, afterStaticPin, canEdit, currentBoxes, select, setState, toast, useI18n, useStudio } from "../store";

type StaticPlan = { tracks: number; boxes: number; filled: number; overlaps: number };

/** Pin every static object and fill it into the frames where it is seen (preview first, one undoable action). */
function StaticPins() {
  const s = useStudio();
  const { t } = useI18n();
  const [plan, setPlan] = useState<StaticPlan | null>(null);
  const [busy, setBusy] = useState<"plan" | "apply" | null>(null);
  const run = async (what: "plan" | "apply") => {
    if (!s.sid || (what === "apply" && (!canEdit() || !window.confirm(t("auto.staticConfirm", { n: plan?.tracks ?? 0, f: plan?.filled ?? 0 }))))) return;
    setBusy(what);
    try {
      if (what === "plan") setPlan(await api.staticPlan(s.sid));
      else {
        const r = await api.staticApply(s.sid);
        await afterStaticPin(r);
        setPlan(null);
      }
    } catch (e) {
      toast(t("toast.opFailed", { msg: (e as Error).message }), "error");
    } finally {
      setBusy(null);
    }
  };
  return (
    <div className="section">
      <h4><Anchor size={12} /> {t("auto.static")}</h4>
      <p className="muted" style={{ marginTop: 0 }}>{t("auto.staticHint")}</p>
      {plan ? <div className="static-fill" style={{ marginBottom: 8 }}>{t("auto.staticPlan", { n: plan.tracks, b: plan.boxes, f: plan.filled, o: plan.overlaps })}</div> : null}
      <div className="row">
        <button className="btn sm" disabled={!!busy} onClick={() => void run("plan")}>{busy === "plan" ? <Loader2 size={12} className="spin" /> : <ScanSearch size={12} />} {t("auto.staticPreview")}</button>
        <button className="btn sm primary" disabled={!plan || !!busy || s.mode !== "edit"} onClick={() => void run("apply")}>
          {busy === "apply" ? <Loader2 size={12} className="spin" /> : <Anchor size={12} />} {t("auto.staticApply")}
        </button>
      </div>
      {busy ? <div className="hint" style={{ marginTop: 6 }}>{t("auto.staticSlow")}</div> : null}
    </div>
  );
}

export default function AutomationPanel() {
  const s = useStudio();
  const { t, lang } = useI18n();
  const sid = s.sid!;
  const [models, setModels] = useState<ModelProfile[]>([]);
  const [model, setModel] = useState("");
  const [threshold, setThreshold] = useState(0.3);
  const [detecting, setDetecting] = useState(false);
  const [checks, setChecks] = useState<{ frame: number; rows: { id: string; track: string | null; cls: string; r: EvalResult | null }[] } | null>(null);
  const [checking, setChecking] = useState(false);
  const [job, setJob] = useState<Job | null>(null);
  const [range, setRange] = useState<[number, number]>([1, s.session?.sequence.total_frames ?? 1]);

  useEffect(() => {
    api.models(sid).then((r) => {
      const usable = r.profiles.filter((p) => p.is_available && (p.dataset_id ? p.dataset_id === "radelft" : true) && (p.provider ?? "openpcdet") === "openpcdet");
      setModels(usable);
      setModel((m) => m || usable.find((p) => p.id.endsWith("pv_rcnn_kitti"))?.id || usable[0]?.id || "");
    }).catch(() => setModels([]));
  }, [sid]);

  useEffect(() => {
    if (!job || ["completed", "failed", "cancelled"].includes(job.status)) return;
    const timer = window.setInterval(() => api.job(job.id).then(setJob).catch(() => undefined), 1500);
    return () => window.clearInterval(timer);
  }, [job]);

  const proposals = s.proposals[s.frame] || [];
  const detect = async () => {
    setDetecting(true);
    try {
      const r = await api.detect(sid, s.frame, model, threshold);
      const existing = currentBoxes();
      // Hide proposals that coincide with an existing box (centre within 1.2 m).
      const fresh = r.boxes.filter((p) => !existing.some((b) => Math.hypot(b.center.x - p.center.x, b.center.y - p.center.y) < 1.2));
      setState({ proposals: { ...s.proposals, [s.frame]: fresh } });
      toast(t("auto.detected", { model: model.replace("openpcdet_radelft_", ""), n: r.boxes.length, m: fresh.length }), "ok");
    } catch (e) {
      toast(t("auto.detectFailed", { msg: (e as Error).message }), "error");
    } finally {
      setDetecting(false);
    }
  };

  const recheck = async () => {
    setChecking(true);
    const boxes = currentBoxes();
    const rows: { id: string; track: string | null; cls: string; r: EvalResult | null }[] = [];
    for (const b of boxes) {
      const { _rev, ...box } = b;
      const r = await api.evaluate(sid, s.frame, box).catch(() => null);
      rows.push({ id: b.id, track: b.track_id ?? null, cls: b.class_name, r });
    }
    setChecks({ frame: s.frame, rows });
    setChecking(false);
  };

  const startTracking = async () => {
    if (!window.confirm(t("auto.trackConfirm"))) return;
    try {
      setJob(await api.startTracking({ sequence_id: sid, start_frame: range[0] - 1, end_frame: range[1] - 1, method: "lidar_only", input_score_threshold: 0.5 }));
    } catch (e) {
      toast(t("auto.startFailed", { msg: (e as Error).message }), "error");
    }
  };

  const layers = s.session?.layers;
  return (
    <div className="panel">
      <div className="panel-body">
        <StaticPins />
        <div className="section">
          <h4><ScanSearch size={12} /> {t("auto.detect")}</h4>
          <div className="col">
            <select className="input" value={model} onChange={(e) => setModel(e.target.value)}>
              {models.map((m) => <option key={m.id} value={m.id}>{m.id.replace("openpcdet_radelft_", "")} · {m.class_names.join("/")}</option>)}
            </select>
            <div className="row">
              <span className="muted">{t("auto.threshold")}</span>
              <input type="range" min={0.1} max={0.9} step={0.05} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} className="grow" />
              <span className="mono">{threshold.toFixed(2)}</span>
            </div>
            <button className="btn primary" disabled={!model || detecting} onClick={() => void detect()}>{detecting ? <Loader2 size={13} className="spin" /> : <Cpu size={13} />} {t("auto.run", { n: s.frame + 1 })}</button>
            <p className="faint" style={{ margin: 0, fontSize: 11 }}>{t("auto.hint")}</p>
          </div>
          {proposals.length ? (
            <div style={{ marginTop: 8 }}>
              {proposals.map((p) => (
                <div key={p.id} className="row" style={{ padding: "4px 0", borderBottom: "1px solid var(--border)" }}>
                  <span style={{ width: 8, height: 8, borderRadius: 2, background: classColor(p.class_name) }} />
                  <span className="grow">{className(p.class_name, lang)}</span>
                  <span className="mono muted">{fixed(p.score)} · {Math.hypot(p.center.x, p.center.y).toFixed(1)} m</span>
                  <button className="btn sm" onClick={() => void adoptProposal(p)}>{t("auto.adopt")}</button>
                </div>
              ))}
              <div className="row" style={{ marginTop: 6 }}>
                <button className="btn sm" onClick={() => proposals.forEach((p) => void adoptProposal(p))}><CheckCheck size={12} /> {t("auto.adoptAll")}</button>
                <button className="btn sm ghost" onClick={() => setState({ proposals: { ...s.proposals, [s.frame]: [] } })}><X size={12} /> {t("auto.clear")}</button>
              </div>
            </div>
          ) : null}
        </div>

        <div className="section">
          <h4><Bot size={12} /> {t("auto.recheck")}</h4>
          <p className="faint" style={{ margin: "0 0 8px", fontSize: 11 }}>{t("auto.recheckHint")}</p>
          <button className="btn" disabled={checking || !s.session?.review} onClick={() => void recheck()}>{checking ? <Loader2 size={13} className="spin" /> : <Play size={13} />} {t("auto.recheckRun", { n: currentBoxes(s).length })}</button>
          {checks && checks.frame === s.frame ? (
            <div style={{ marginTop: 8 }}>
              {checks.rows.map((row) => {
                const cat = row.r?.category ?? "uncertain";
                const color = cat === "supported" ? CATEGORY_COLORS.supported : cat === "problem" ? CATEGORY_COLORS.problem : CATEGORY_COLORS.uncertain;
                return (
                  <button key={row.id} className="list-item" style={{ padding: "5px 8px" }} onClick={() => select(row.id, { focus: true })}>
                    <div className="row">
                      <span style={{ width: 8, height: 8, borderRadius: 4, background: color }} />
                      <span className="mono grow ellipsis">{row.track ?? row.id}</span>
                      <span className="muted">{className(row.cls, lang)}</span>
                      <span className="mono" style={{ color }}>{row.r?.good_view ? `${((row.r.mask_ratio ?? 0) * 100).toFixed(0)}%` : "—"}</span>
                    </div>
                  </button>
                );
              })}
            </div>
          ) : null}
        </div>

        <div className="section">
          <h4><Layers3 size={12} /> {t("auto.layers")}</h4>
          <dl className="kv">
            <dt>{t("auto.activeLayer")}</dt><dd>{layers?.active ?? "—"}</dd>
            {layers?.chain.slice(1).map((l, i) => <Fragment key={l}><dt>{t("auto.parent", { n: i + 1 })}</dt><dd>{l}</dd></Fragment>)}
            <dt>{t("auto.review")}</dt><dd>{s.session?.review ? `${s.session.review.run_id} · ${s.session.review.analysis_version}` : "—"}</dd>
          </dl>
          <p className="faint" style={{ fontSize: 11, marginBottom: 0 }}>{t("auto.layersHint")}</p>
        </div>

        <div className="section">
          <h4><Play size={12} /> {t("auto.tracking")}</h4>
          <div className="row">
            <input className="input mono" style={{ width: 80 }} type="number" value={range[0]} onChange={(e) => setRange([Number(e.target.value), range[1]])} onKeyDown={(e) => e.stopPropagation()} />
            <span className="faint">–</span>
            <input className="input mono" style={{ width: 80 }} type="number" value={range[1]} onChange={(e) => setRange([range[0], Number(e.target.value)])} onKeyDown={(e) => e.stopPropagation()} />
            <button className="btn sm" onClick={() => void startTracking()}>{t("auto.start")}</button>
          </div>
          {job ? (
            <div style={{ marginTop: 8 }}>
              <div className="row"><span className="grow">{job.task_name} · {job.status}</span><span className="mono">{(job.progress * 100).toFixed(0)}%</span></div>
              <div className="progress" style={{ marginTop: 4 }}><span style={{ width: `${job.progress * 100}%` }} /></div>
              <p className="muted" style={{ fontSize: 11 }}>{job.error ?? job.message}</p>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
