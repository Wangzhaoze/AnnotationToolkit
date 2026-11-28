import { useCallback, useEffect, useRef, useState } from "react";
import { Filter, Loader2, Play, Plus, Route as RouteIcon, ScanSearch, Square, Upload, X } from "lucide-react";
import { api } from "../lib/api";
import type { Key } from "../lib/i18n";
import { className } from "../lib/labels";
import type { ModelProfile, PipelinePreview, PipelineRoute, PipelineSettings, PipelineStatus } from "../lib/types";
import { afterPublish, canEdit, toast, useI18n, useStudio } from "../store";
import { SYNC_OFF } from "../sync";

const REASONS: Record<string, Key> = {
  below_score: "pl.reason.below_score", class_competition: "pl.reason.class_competition", out_of_range: "pl.reason.out_of_range",
  few_points: "pl.reason.few_points", overlap: "pl.reason.overlap", behind: "pl.reason.behind", short_tracks: "pl.reason.short_tracks", low_score_tracks: "pl.reason.low_score_tracks",
};
const shortModel = (id: string) => id.replace(/^openpcdet_radelft_/, "");

/** Number input; with ``zero`` set, 0 shows as that symbol (e.g. ∞ for no limit) and clearing the field sets 0. */
function Num({ value, step, min, max, onChange, disabled, width = 58, zero }: {
  value: number; step: number; min?: number; max?: number; onChange: (v: number) => void; disabled?: boolean; width?: number; zero?: string;
}) {
  return (
    <input className="input mono" style={{ width }} type="number" value={zero && value === 0 ? "" : value} placeholder={zero} step={step} min={min} max={max} disabled={disabled}
      onChange={(e) => (e.target.value !== "" ? onChange(Number(e.target.value)) : zero && onChange(0))} onKeyDown={(e) => e.stopPropagation()} />
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return <label className="pl-field"><span className="muted">{label}</span>{children}</label>;
}

function RouteEditor({ route, models, labels, disabled, onChange, onRemove }: {
  route: PipelineRoute; models: ModelProfile[]; labels: string[]; disabled: boolean; onChange: (r: PipelineRoute) => void; onRemove: () => void;
}) {
  const { t, lang } = useI18n();
  const profile = models.find((m) => m.id === route.model);
  const unmapped = (profile?.class_names ?? []).filter((n) => !route.classes[n]);
  const setClass = (native: string, label: string | null) => {
    const classes = { ...route.classes };
    if (label) classes[native] = label;
    else delete classes[native];
    onChange({ ...route, classes });
  };
  return (
    <div className={`pl-route${route.enabled ? "" : " off"}`}>
      <div className="row">
        <input type="checkbox" checked={route.enabled} disabled={disabled} onChange={(e) => onChange({ ...route, enabled: e.target.checked })} />
        <select className="input grow" value={route.model} disabled={disabled} onChange={(e) => onChange({ ...route, model: e.target.value, classes: {} })}>
          {profile ? null : <option value={route.model}>{shortModel(route.model)}</option>}
          {models.map((m) => <option key={m.id} value={m.id}>{shortModel(m.id)}</option>)}
        </select>
        <button className="btn icon sm ghost" disabled={disabled} onClick={onRemove}><X size={13} /></button>
      </div>
      <div className="pl-classes">
        {Object.entries(route.classes).map(([native, label]) => (
          <span key={native} className="pl-class">
            <span className="mono">{native}</span>→
            <select className="input" value={label} disabled={disabled} onChange={(e) => setClass(native, e.target.value)}>
              {labels.map((l) => <option key={l} value={l}>{className(l, lang)}</option>)}
            </select>
            <button className="btn icon sm ghost" disabled={disabled} onClick={() => setClass(native, null)}><X size={11} /></button>
          </span>
        ))}
        {unmapped.length ? (
          <select className="input pl-add" value="" disabled={disabled} onChange={(e) => e.target.value && setClass(e.target.value, labels[0])}>
            <option value="">+ {t("pl.addClass")}</option>
            {unmapped.map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
        ) : null}
      </div>
      <div className="row wrap">
        <Field label={t("pl.minScore")}><Num value={route.min_score} step={0.05} min={0.1} max={1} disabled={disabled} onChange={(v) => onChange({ ...route, min_score: v })} /></Field>
        <Field label={t("pl.trackMinScore")}><Num value={route.track_min_score} step={0.05} min={0.1} max={1} disabled={disabled} onChange={(v) => onChange({ ...route, track_min_score: v })} /></Field>
      </div>
    </div>
  );
}

function Counts({ rows }: { rows: [string, number][] }) {
  return <div className="pl-counts">{rows.map(([k, v]) => <span key={k} className="chip">{k} <b>{v.toLocaleString()}</b></span>)}</div>;
}

export default function PipelinePanel() {
  const s = useStudio();
  const { t, lang } = useI18n();
  const sid = s.sid!;
  const [status, setStatus] = useState<PipelineStatus | null>(null);
  const [draft, setDraft] = useState<PipelineSettings | null>(null);
  const [models, setModels] = useState<ModelProfile[]>([]);
  const [preview, setPreview] = useState<PipelinePreview | null>(null);
  const [previewing, setPreviewing] = useState(false);
  const publishing = useRef(false);
  const dirty = useRef(false);
  const readOnly = s.mode !== "edit";

  const refresh = useCallback(async () => {
    const next = await api.pipeline(sid);
    setStatus(next);
    if (!dirty.current) setDraft(next.settings);
    if (publishing.current && next.job?.kind === "publish" && next.job.status !== "running") {
      publishing.current = false;
      if (next.job.status === "done") {
        toast(t("toast.published", { run: next.job.run_id ?? "" }), "ok");
        // Synced windows start over when the server announces the publish; a standalone one does it here.
        if (SYNC_OFF) await afterPublish();
      } else toast(t("toast.opFailed", { msg: next.job.error ?? next.job.status }), "error");
    }
  }, [sid, t]);

  useEffect(() => {
    void refresh().catch(() => undefined);
    api.models(sid).then((r) => setModels(r.profiles.filter((p) => p.is_available && p.dataset_id === "radelft" && (p.provider ?? "openpcdet") === "openpcdet")))
      .catch(() => setModels([]));
  }, [sid, refresh]);

  const running = status?.job?.status === "running";
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => void refresh().catch(() => undefined), 1500);
    return () => window.clearInterval(timer);
  }, [running, refresh]);

  // Settings are kept on the server, so the next window (or the next session) starts from them.
  useEffect(() => {
    if (!draft || !dirty.current || readOnly) return;
    const timer = window.setTimeout(() => {
      api.pipelineSettings(sid, draft).then(() => { dirty.current = false; }).catch((e) => toast(t("toast.opFailed", { msg: (e as Error).message }), "error"));
    }, 700);
    return () => window.clearTimeout(timer);
  }, [draft, sid, readOnly, t]);

  if (!status || !draft) return <div className="panel"><div className="empty"><Loader2 size={16} className="spin" /></div></div>;

  const edit = (next: PipelineSettings) => {
    dirty.current = true;
    setDraft(next);
    setPreview(null);
  };
  const setRoute = (k: number, r: PipelineRoute) => edit({ ...draft, detection: { routes: draft.detection.routes.map((x, i) => (i === k ? r : x)) } });
  const setFilter = (patch: Partial<PipelineSettings["filter"]>) => edit({ ...draft, filter: { ...draft.filter, ...patch } });
  const setTracking = (patch: Partial<PipelineSettings["tracking"]>) => edit({ ...draft, tracking: { ...draft.tracking, ...patch } });
  const addRoute = () => {
    const used = new Set(draft.detection.routes.map((r) => r.id));
    let n = draft.detection.routes.length + 1;
    while (used.has(`model${n}`)) n++;
    edit({ ...draft, detection: { routes: [...draft.detection.routes, { id: `model${n}`, model: models[0]?.id ?? "", enabled: true, classes: {}, min_score: 0.5, track_min_score: 0.6 }] } });
  };

  const run = async (fn: () => Promise<unknown>) => {
    if (!canEdit()) return;
    try {
      dirty.current = false;
      await fn();
      await refresh();
    } catch (e) {
      toast(t("toast.opFailed", { msg: (e as Error).message }), "error");
    }
  };
  const doPreview = async () => {
    setPreviewing(true);
    try {
      setPreview(await api.pipelinePreview(sid, draft));
    } catch (e) {
      toast(t("toast.opFailed", { msg: (e as Error).message }), "error");
    } finally {
      setPreviewing(false);
    }
  };
  const publish = () => {
    const staged = status.tracking;
    if (!staged || !canEdit() || !window.confirm(t("pl.publishConfirm", { run: staged.run_id }))) return;
    publishing.current = true;
    api.pipelinePublish(sid).then(refresh).catch((e) => {
      publishing.current = false;
      toast(t("toast.opFailed", { msg: (e as Error).message }), "error");
    });
  };

  const job = status.job;
  const busy = (kind: string) => running && job?.kind === kind;
  const staticOff = readOnly || !draft.tracking.static_link;
  const det = status.detection;
  const enabledModels = [...new Set(draft.detection.routes.filter((r) => r.enabled).map((r) => r.model))];
  const missing = enabledModels.filter((m) => !det?.models[m]?.complete);
  const detected = !!det && !missing.length;
  const staged = status.tracking?.status === "staged" ? status.tracking : null;
  const classRows = (classes: Record<string, number>) => Object.entries(classes).sort((a, b) => b[1] - a[1]).map(([k, v]) => [className(k, lang), v] as [string, number]);
  const removedRows = (removed: Record<string, number>) =>
    Object.entries(removed).filter(([k, v]) => REASONS[k] && v).map(([k, v]) => [t(REASONS[k]), v] as [string, number]);

  return (
    <div className="panel pipeline">
      <div className="panel-body">
        <div className="section">
          <h4><ScanSearch size={12} /> {t("pl.detect")}<span className="grow" />{det ? <span className="mono pl-run">{det.run_id}</span> : null}</h4>
          <div className="col">
            {draft.detection.routes.map((r, k) => (
              <RouteEditor key={k} route={r} models={models} labels={status.labels} disabled={readOnly || running}
                onChange={(next) => setRoute(k, next)} onRemove={() => edit({ ...draft, detection: { routes: draft.detection.routes.filter((_, i) => i !== k) } })} />
            ))}
            <button className="btn sm ghost" style={{ alignSelf: "flex-start" }} disabled={readOnly || running} onClick={addRoute}><Plus size={12} /> {t("pl.addModel")}</button>
            {enabledModels.map((m) => {
              const done = det?.models[m]?.frames ?? 0;
              const total = det?.frames ?? s.session?.sequence.total_frames ?? 1;
              return (
                <div key={m} className="pl-progress">
                  <div className="row"><span className="mono grow ellipsis">{shortModel(m)}</span><span className="mono muted">{t("pl.frames", { n: done, total })}</span></div>
                  <div className="progress"><span style={{ width: `${(100 * done) / total}%` }} /></div>
                </div>
              );
            })}
            <div className="row">
              <button className={`btn sm${detected ? "" : " primary"}`} disabled={readOnly || running || !enabledModels.length} onClick={() => void run(() => api.pipelineDetect(sid, draft, true))}>
                {busy("detect") ? <Loader2 size={12} className="spin" /> : <Play size={12} />} {t("pl.detectRun")}
              </button>
              {det && missing.length && !running ? (
                <button className="btn sm" disabled={readOnly} onClick={() => void run(() => api.pipelineDetect(sid, draft, false))}>{t("pl.continue")}</button>
              ) : null}
              {busy("detect") ? <button className="btn sm ghost" disabled={readOnly} onClick={() => void api.pipelineCancel(sid).then(refresh)}><Square size={11} /> {t("pl.stop")}</button> : null}
            </div>
          </div>
        </div>

        <div className="section">
          <h4><Filter size={12} /> {t("pl.filter")}</h4>
          <div className="pl-grid">
            <Field label={t("pl.range")}>
              <span className="row"><Num value={draft.filter.min_range_m} step={0.5} min={0} disabled={readOnly} onChange={(v) => setFilter({ min_range_m: v })} />–
                <Num value={draft.filter.max_range_m} step={5} min={5} disabled={readOnly} onChange={(v) => setFilter({ max_range_m: v })} /></span>
            </Field>
            <Field label={t("pl.minPoints")}><Num value={draft.filter.min_points} step={1} min={0} disabled={readOnly} onChange={(v) => setFilter({ min_points: Math.round(v) })} /></Field>
            <Field label={t("pl.overlap")}><Num value={draft.filter.overlap_ratio} step={0.05} min={0.05} max={1} disabled={readOnly} onChange={(v) => setFilter({ overlap_ratio: v })} /></Field>
            <Field label={t("pl.overlapRule")}>
              <div className="seg">
                <button className={draft.filter.overlap === "priority" ? "on" : ""} disabled={readOnly} onClick={() => setFilter({ overlap: "priority" })}>{t("pl.overlapPriority")}</button>
                <button className={draft.filter.overlap === "score" ? "on" : ""} disabled={readOnly} onClick={() => setFilter({ overlap: "score" })}>{t("pl.overlapScore")}</button>
              </div>
            </Field>
          </div>
          <label className="row pl-check"><input type="checkbox" checked={draft.filter.front_only} disabled={readOnly} onChange={(e) => setFilter({ front_only: e.target.checked })} /> {t("pl.frontOnly")}</label>
          <label className="row pl-check"><input type="checkbox" checked={draft.filter.class_competition} disabled={readOnly} onChange={(e) => setFilter({ class_competition: e.target.checked })} /> {t("pl.competition")}</label>
          <div className="row" style={{ marginTop: 8 }}>
            <button className="btn sm" disabled={!detected || previewing} onClick={() => void doPreview()}>{previewing ? <Loader2 size={12} className="spin" /> : <Filter size={12} />} {t("pl.preview")}</button>
            {preview ? <span className="muted">{t("pl.boxes", { n: preview.boxes.toLocaleString() })}</span> : null}
          </div>
          {preview ? (
            <>
              <Counts rows={classRows(preview.classes)} />
              <div className="pl-removed"><span className="faint">{t("pl.removed")}</span><Counts rows={removedRows(preview.removed)} /></div>
            </>
          ) : null}
        </div>

        <div className="section">
          <h4><RouteIcon size={12} /> {t("pl.track")}<span className="grow" />{status.tracking ? <span className="mono pl-run">{status.tracking.run_id}</span> : null}</h4>
          <div className="pl-grid">
            <Field label={t("pl.association")}><Num value={draft.tracking.association_m} step={0.1} min={0.2} disabled={readOnly} onChange={(v) => setTracking({ association_m: v })} /></Field>
            <Field label={t("pl.maxGap")}><Num value={draft.tracking.max_gap_frames} step={1} min={0} disabled={readOnly} onChange={(v) => setTracking({ max_gap_frames: Math.round(v) })} /></Field>
            <Field label={t("pl.velocityWindow")}><Num value={draft.tracking.velocity_window} step={1} min={2} max={30} disabled={readOnly} onChange={(v) => setTracking({ velocity_window: Math.round(v) })} /></Field>
            <Field label={t("pl.zGate")}><Num value={draft.tracking.z_gate_m} step={0.1} min={0.2} max={5} disabled={readOnly} onChange={(v) => setTracking({ z_gate_m: v })} /></Field>
            <Field label={t("pl.minFrames")}><Num value={draft.tracking.min_frames} step={1} min={1} disabled={readOnly} onChange={(v) => setTracking({ min_frames: Math.round(v) })} /></Field>
            <Field label={t("pl.sizeTopK")}><Num value={draft.tracking.size_top_k} step={1} min={1} disabled={readOnly} onChange={(v) => setTracking({ size_top_k: Math.round(v) })} /></Field>
          </div>
          <label className="row pl-check"><input type="checkbox" checked={draft.tracking.cross_class} disabled={readOnly} onChange={(e) => setTracking({ cross_class: e.target.checked })} /> {t("pl.crossClass")}</label>
          <label className="row pl-check"><input type="checkbox" checked={draft.tracking.keep_edits} disabled={readOnly} onChange={(e) => setTracking({ keep_edits: e.target.checked })} /> {t("pl.keepEdits")}</label>
          <div className={`pl-sub${draft.tracking.static_link ? "" : " off"}`}>
            <label className="row pl-check"><input type="checkbox" checked={draft.tracking.static_link} disabled={readOnly} onChange={(e) => setTracking({ static_link: e.target.checked })} /> <b>{t("pl.static")}</b></label>
            <div className="pl-classes">
              {status.labels.map((l) => {
                const on = draft.tracking.static_classes.includes(l);
                return (
                  <button key={l} className={`chip click${on ? " on" : ""}`} disabled={readOnly || !draft.tracking.static_link}
                    onClick={() => setTracking({ static_classes: on ? draft.tracking.static_classes.filter((x) => x !== l) : [...draft.tracking.static_classes, l] })}>
                    {className(l, lang)}
                  </button>
                );
              })}
            </div>
            <div className="pl-grid">
              <Field label={t("pl.staticRadius")}><Num value={draft.tracking.static_radius_m} step={0.1} min={0.2} max={5} disabled={staticOff} onChange={(v) => setTracking({ static_radius_m: v })} /></Field>
              <Field label={t("pl.staticWindow")}><Num value={draft.tracking.static_window_frames} step={10} min={0} zero="∞" disabled={staticOff} onChange={(v) => setTracking({ static_window_frames: Math.round(v) })} /></Field>
              <Field label={t("pl.staticMinFrames")}><Num value={draft.tracking.static_min_frames} step={1} min={1} disabled={staticOff} onChange={(v) => setTracking({ static_min_frames: Math.round(v) })} /></Field>
              <Field label={t("pl.staticSpread")}><Num value={draft.tracking.static_spread_m} step={0.1} min={0.1} max={3} disabled={staticOff} onChange={(v) => setTracking({ static_spread_m: v })} /></Field>
              <Field label={t("pl.staticSpeed")}><Num value={draft.tracking.static_speed_mps} step={0.1} min={0.05} max={3} disabled={staticOff} onChange={(v) => setTracking({ static_speed_mps: v })} /></Field>
              <Field label={t("pl.staticFillPoints")}><Num value={draft.tracking.static_fill_points} step={1} min={1} disabled={staticOff || !draft.tracking.static_fill} onChange={(v) => setTracking({ static_fill_points: Math.round(v) })} /></Field>
              <Field label={t("pl.staticFillWindow")}><Num value={draft.tracking.static_fill_frames} step={10} min={0} zero="∞" disabled={staticOff || !draft.tracking.static_fill} onChange={(v) => setTracking({ static_fill_frames: Math.round(v) })} /></Field>
            </div>
            <div className="row" style={{ gap: 14 }}>
              <label className="row pl-check"><input type="checkbox" checked={draft.tracking.static_pin} disabled={staticOff} onChange={(e) => setTracking({ static_pin: e.target.checked })} /> {t("pl.staticPin")}</label>
              <label className="row pl-check"><input type="checkbox" checked={draft.tracking.static_fill} disabled={staticOff} onChange={(e) => setTracking({ static_fill: e.target.checked })} /> {t("pl.staticFill")}</label>
            </div>
          </div>
          <div className="row" style={{ marginTop: 8 }}>
            <button className={`btn sm${detected && !staged ? " primary" : ""}`} disabled={readOnly || running || !detected} onClick={() => void run(() => api.pipelineTrack(sid, draft))}>
              {busy("track") ? <Loader2 size={12} className="spin" /> : <RouteIcon size={12} />} {t("pl.trackRun")}
            </button>
            {busy("track") && job ? <span className="mono muted">{t("pl.frames", { n: job.done, total: job.total })}</span> : null}
          </div>
          {status.tracking?.totals ? (
            <>
              <div className="row pl-summary">
                <b>{t("pl.tracks", { n: status.tracking.totals.tracks.toLocaleString() })}</b>
                <span>{t("pl.boxes", { n: status.tracking.totals.boxes.toLocaleString() })}</span>
                {Object.entries(status.tracking.motion ?? {}).map(([k, v]) => (
                  <span key={k} className="muted">{t(k === "static" ? "motion.static" : k === "dynamic" ? "motion.moving" : "motion.uncertain")} {v}</span>
                ))}
              </div>
              <Counts rows={Object.entries(status.tracking.classes ?? {}).sort((a, b) => b[1].tracks - a[1].tracks).map(([k, v]) => [className(k, lang), v.tracks] as [string, number])} />
              {status.tracking.static || status.tracking.kept ? (
                <Counts rows={[
                  ...(status.tracking.static ? [[t("pl.res.static"), status.tracking.static.objects], [t("pl.res.linked"), status.tracking.static.linked],
                    [t("pl.res.filled"), status.tracking.static.filled]] as [string, number][] : []),
                  ...(status.tracking.kept ? [[t("pl.res.kept"), status.tracking.kept.tracks], [t("pl.res.deleted"), status.tracking.kept.deleted]] as [string, number][] : []),
                ]} />
              ) : null}
              <div className="pl-removed"><span className="faint">{t("pl.removed")}</span><Counts rows={removedRows(status.tracking.dropped ?? {})} /></div>
            </>
          ) : null}
        </div>

        <div className="section">
          <h4><Upload size={12} /> {t("pl.publish")}</h4>
          <dl className="kv">
            <dt>{t("pl.active")}</dt><dd className="ellipsis">{status.active_layer ?? "—"}</dd>
            <dt>{t("pl.staged")}</dt><dd className="ellipsis">{staged?.run_id ?? "—"}</dd>
          </dl>
          <div className="row" style={{ marginTop: 8 }}>
            <button className="btn sm primary" disabled={readOnly || running || !staged} onClick={publish}>
              {busy("publish") ? <Loader2 size={12} className="spin" /> : <Upload size={12} />} {t("pl.publishRun")}
            </button>
            {busy("publish") && job ? <span className="mono muted">{t("pl.files", { n: job.done, total: job.total })}</span> : null}
          </div>
          {status.published.length ? (
            <div className="pl-history">
              {status.published.slice().reverse().map((p) => (
                <div key={p.run_id + p.at} className="row">
                  <span className="mono grow ellipsis">{p.run_id}</span>
                  <span className="faint">{new Date(p.at).toLocaleString(lang === "zh" ? "zh-CN" : "en-GB", { dateStyle: "short", timeStyle: "short" })}</span>
                </div>
              ))}
            </div>
          ) : null}
        </div>
        {job?.status === "failed" ? <div className="section pl-error">{job.error}</div> : null}
      </div>
    </div>
  );
}
