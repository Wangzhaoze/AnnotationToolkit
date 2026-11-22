import { useEffect, useState } from "react";
import { Check, CircleSlash, Info, Loader2, Sparkles, Trash2, Wand2, X } from "lucide-react";
import { api } from "../lib/api";
import { deg, dist2, rad, wrapAngle } from "../lib/geometry";
import {
  CATEGORY_COLORS, CLASS_ORDER, ROLE_COLORS, className, classColor, confidenceName, fixed, issueExplain, issueName, localize, pct, reasonText, stageName,
} from "../lib/labels";
import type { Box, EvalResult, FrameIssue, SuggestionOption } from "../lib/types";
import {
  apply, closeCase, currentBoxes, decide, deleteBox, editBox, editState, isDraftable, issuesFor, loadSuggestion, setState, setStatic, takeOption, updateBox,
  useI18n, useStudio, withLabel,
} from "../store";
import DraftBar from "../components/DraftBar";
import NumField from "../components/NumField";
import TrackActions from "../components/TrackActions";

function Metric({ label, value, color }: { label: string; value?: number | null; color: string }) {
  return (
    <div className="metric">
      <span className="muted">{label}</span>
      <span className="mono">{pct(value)}</span>
      <div className="bar"><span style={{ width: `${Math.max(0, Math.min(1, value ?? 0)) * 100}%`, background: color }} /></div>
    </div>
  );
}

function verdictKey(category?: string) {
  return category === "supported" ? "eval.supported" : category === "problem" ? "eval.problem" : "eval.uncertain";
}

function EvalSummary({ result }: { result: EvalResult }) {
  const { t, lang } = useI18n();
  const color = result.category === "supported" ? CATEGORY_COLORS.supported : result.category === "problem" ? CATEGORY_COLORS.problem : CATEGORY_COLORS.uncertain;
  return (
    <div>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <span className="muted">{t("insp.recheck")}</span>
        <span className="tag" style={{ background: color + "26", color }}>{t(verdictKey(result.category))}</span>
      </div>
      {result.good_view ? (
        <>
          <Metric label={t("m.maskRatio")} value={result.mask_ratio} color={color} />
          <Metric label={t("m.coverage")} value={result.coverage} color={color} />
          <div className="muted" style={{ fontSize: 11 }}>{t("m.cameraLine", { cls: className(result.camera_class, lang) || "—", score: fixed(result.camera_score), n: result.visible_points ?? "—" })}</div>
        </>
      ) : (
        <div className="muted" style={{ fontSize: 11 }}>{(result.reasons || []).map((r) => reasonText(r, lang)).join("；") || t("m.notObservable")}</div>
      )}
    </div>
  );
}

function IssueCard({ issue, sid }: { issue: FrameIssue; sid: string }) {
  const { t, lang } = useI18n();
  const [big, setBig] = useState(false);
  const type = issue.issue_types[0];
  const color = issue.category === "problem" ? (issue.source === "lidar" ? CATEGORY_COLORS.lidar : CATEGORY_COLORS.problem) : issue.category === "supported" ? CATEGORY_COLORS.supported : CATEGORY_COLORS.uncertain;
  const status = issue.status === "pending" ? "issue.pending" : issue.status === "accepted" ? "issue.accepted" : issue.status === "ignored" ? "issue.ignored" : "issue.resolved";
  return (
    <div className="card issue" style={{ borderLeftColor: color }}>
      <h5>
        <span style={{ color }}>{issue.issue_types.map((x) => issueName(x, lang)).join(" / ")}</span>
        <span className="grow" />
        <span className="chip">{t(status)}</span>
      </h5>
      {issueExplain(type, lang) ? <p>{issueExplain(type, lang)}</p> : null}
      {issue.source === "camera" && issue.mask_ratio != null ? (
        <>
          <Metric label={t("m.maskRatio")} value={issue.mask_ratio} color={color} />
          <Metric label={t("m.coverage")} value={issue.coverage} color={color} />
          <div className="muted" style={{ fontSize: 11 }}>{t("issue.cameraLine", { cls: className(issue.camera_class, lang) || "—", score: fixed(issue.camera_score), d: fixed(issue.distance, 1) })}</div>
        </>
      ) : null}
      {issue.reasons?.length ? <p>{issue.reasons.map((r) => reasonText(r, lang)).join("；")}</p> : null}
      {issue.stale ? <p style={{ color: CATEGORY_COLORS.missing }}>{t("issue.stale")}</p> : null}
      {issue.source === "camera" && issue.category !== "uncertain" ? (
        <>
          <img className="evidence" style={{ marginTop: 8 }} src={api.evidenceUrl(sid, issue.id)} alt="" onClick={() => setBig(true)} loading="lazy" />
          {big ? (
            <div className="modal-backdrop" onClick={() => setBig(false)} style={{ placeItems: "center", paddingTop: 0 }}>
              <img className="lightbox" src={api.evidenceUrl(sid, issue.id, false)} alt="" />
            </div>
          ) : null}
        </>
      ) : null}
    </div>
  );
}

function SuggestionCard({ option }: { option: SuggestionOption }) {
  const s = useStudio();
  const { t, lang } = useI18n();
  const previewing = !!s.preview && !!option.preview && s.previewOption?.id === option.id;
  const draftable = isDraftable(option, s.frame);
  const label = localize(option.label, lang);
  const run = async () => {
    if (!draftable && option.kind === "delete" && !window.confirm(t("sug.confirmTrack", { label }))) return;
    await takeOption(option);
  };
  const conf = { high: CATEGORY_COLORS.supported, medium: CATEGORY_COLORS.missing, low: CATEGORY_COLORS.uncertain }[option.confidence];
  return (
    <div className={`card suggest ${previewing ? "previewing" : ""}`}
      onMouseEnter={() => option.preview && setState({ preview: option.preview, previewOption: option })}
      onMouseLeave={() => s.previewOption?.id === option.id && setState({ preview: null, previewOption: null })}>
      <h5>
        <Sparkles size={13} color={ROLE_COLORS.suggestion} /> <span className="grow">{label}</span>
        <span className="tag" style={{ background: conf + "22", color: conf }}>{t("sug.conf", { c: confidenceName(option.confidence, lang) })}</span>
      </h5>
      <p>{localize(option.detail, lang)}</p>
      {option.after ? (
        <div className="delta">
          <span>{t("sug.mask")} <b>{pct(option.before?.mask_ratio)}</b> → <b style={{ color: CATEGORY_COLORS.supported }}>{pct(option.after.mask_ratio)}</b></span>
          <span>{t("sug.cover")} <b>{pct(option.before?.coverage)}</b> → <b style={{ color: CATEGORY_COLORS.supported }}>{pct(option.after.coverage)}</b></span>
          <span>{t("sug.verdict")} <b>{t(verdictKey(option.after.category))}</b></span>
        </div>
      ) : null}
      <div className="row" style={{ marginTop: 8 }}>
        <span className="chip">{option.scope === "track" ? t("sug.track") : t("sug.frame")}</span>
        <span className="grow" />
        <button className="btn sm primary" disabled={s.busy} title={draftable ? t("sug.intoBoxTip") : undefined}
          onClick={(e) => { e.stopPropagation(); void run(); }}>
          <Wand2 size={12} /> {draftable ? t("sug.intoBox") : t("sug.applyTrack")}
        </button>
      </div>
    </div>
  );
}

function SuggestionsSection({ loading, options }: { loading: boolean; options: SuggestionOption[] }) {
  const { t } = useI18n();
  return (
    <div className="section">
      <h4><Sparkles size={12} /> {t("sug.title")} <span className="faint" style={{ textTransform: "none", letterSpacing: 0 }}>{t("sug.hint")}</span></h4>
      {loading ? <div className="muted row"><Loader2 size={12} className="spin" /> {t("sug.loading")}</div> : null}
      {!loading && !options.length ? <div className="muted">{t("sug.none")}</div> : null}
      {options.map((o) => <SuggestionCard key={o.id} option={o} />)}
    </div>
  );
}

const MARK_KEY = { new: "insp.new", edited: "insp.unsaved", saved: "insp.savedManual", accepted: "insp.accepted" } as const;

export default function Inspector() {
  const s = useStudio();
  const { t, lang } = useI18n();
  const box = currentBoxes(s).find((b) => b.id === s.selectedId) ?? null;
  const issues = issuesFor(s, box);
  const [evalResult, setEval] = useState<{ key: string; result: EvalResult | null; loading: boolean } | null>(null);
  const sid = s.sid!;
  const mark = box ? editState(s, box) : null;
  const dirty = mark === "edited" || mark === "new";

  // Live camera verification of the edited box (debounced).
  const key = box ? `${s.frame}:${box.id}:${box.center.x.toFixed(3)}:${box.center.y.toFixed(3)}:${box.size.x.toFixed(3)}:${box.size.y.toFixed(3)}:${box.size.z.toFixed(3)}:${box.yaw.toFixed(3)}:${box.class_name}` : "";
  useEffect(() => {
    if (!box || !s.session?.review || !dirty) return;
    setEval((e) => ({ key, result: e?.key === key ? e.result : null, loading: true }));
    const timer = window.setTimeout(() => {
      const { _rev, ...draft } = box;
      api.evaluate(sid, s.frame, draft).then((result) => setEval({ key, result, loading: false })).catch(() => setEval({ key, result: null, loading: false }));
    }, 450);
    return () => window.clearTimeout(timer);
  }, [key, dirty]); // eslint-disable-line react-hooks/exhaustive-deps

  const activeCase = s.activeCase;
  const issueForSuggestion = issues.find((i) => i.source === "camera" && i.category === "problem" && i.status === "pending") ?? issues.find((i) => i.source === "lidar" && i.status === "pending");
  const suggestionMatches = s.suggestion && (s.suggestion.issue_id === issueForSuggestion?.id || (activeCase && s.suggestion.frame_index === s.frame && issues.some((i) => i.id === s.suggestion!.issue_id)));

  const ignore = () => {
    const pending = issues.filter((i) => i.status === "pending");
    void decide(pending.filter((i) => i.source === "camera").map((i) => i.id), "ignored", "label.ignore", { id: box?.track_id ?? "" }, false, pending.filter((i) => i.source === "lidar").map((i) => i.id));
  };
  const deleteTrack = () => {
    if (!box?.track_id || !window.confirm(t("confirm.deleteTrack", { id: box.track_id }))) return;
    void apply(withLabel("label.deleteTrack", { id: box.track_id }, { kind: "delete_track", track_ops: [{ op: "delete", track_id: box.track_id }], resolve_tracks: [box.track_id] }));
  };

  if (!box) {
    if (activeCase && (s.suggestion || s.suggestionLoading || s.activeIssue)) {
      const first = Object.keys(activeCase.types)[0];
      return (
        <div className="panel">
          <div className="panel-body">
            <DraftBar floating={false} />
            <div className="section">
              <h4><Info size={12} /> {t("insp.currentCase")}</h4>
              <div className="row"><span className="tag" style={{ background: CATEGORY_COLORS.missing + "22", color: CATEGORY_COLORS.missing }}>{Object.keys(activeCase.types).map((x) => issueName(x, lang)).join(" / ")}</span><b>{activeCase.track_id ?? activeCase.group_id}</b></div>
              <p className="muted" style={{ marginBottom: 0 }}>{issueExplain(first, lang) || activeCase.detail}</p>
              <div className="muted mono" style={{ marginTop: 6 }}>{t("insp.records", { a: activeCase.first + 1, b: activeCase.last + 1, n: activeCase.issues })}</div>
              {s.activeIssue?.nearby_tracks?.length ? <div className="muted" style={{ marginTop: 6 }}>{t("insp.nearby", { list: s.activeIssue.nearby_tracks.map((n) => `${n.track_id} (${n.distance_m.toFixed(1)} m)`).join(", ") })}</div> : null}
            </div>
            <SuggestionsSection loading={s.suggestionLoading} options={s.suggestion?.options ?? []} />
            <div className="section row">
              <button className="btn sm" onClick={() => void closeCase("ignored")}><CircleSlash size={12} /> {t("insp.ignoreCase")}</button>
              <button className="btn sm" onClick={() => void closeCase("resolved")}><Check size={12} /> {t("insp.resolveCase")}</button>
            </div>
          </div>
        </div>
      );
    }
    return <div className="panel"><DraftBar floating={false} /><div className="empty">{t("insp.empty")}<br /><span className="faint">{t("insp.emptyHint")}</span></div></div>;
  }

  const stage = box.tracking?.origin ?? box.source_stage ?? "";
  const isStatic = box.motion_state === "static";
  return (
    <div className="panel">
      <div className="panel-body">
        <DraftBar floating={false} />
        <div className="section">
          <div className="row" style={{ marginBottom: 8, flexWrap: "wrap", rowGap: 6 }}>
            <span style={{ width: 10, height: 10, borderRadius: 3, background: classColor(box.class_name) }} />
            <b className="mono" style={{ fontSize: 13 }}>{box.track_id ?? box.id}</b>
            <span className="chip">{className(box.class_name, lang)}</span>
            <span className="grow" />
            <TrackActions />
          </div>
          <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>
            <span className={`edit-mark ${mark ?? "auto"}`}>{mark ? t(MARK_KEY[mark]) : t("insp.auto")}</span>
            <span className="chip">{stageName(stage, lang)}</span>
            <span className="chip mono">{dist2(box).toFixed(1)} m</span>
            {box.score != null ? <span className="chip mono">score {box.score.toFixed(2)}</span> : null}
          </div>
        </div>

        <div className="section">
          <h4>{t("insp.class")} <span className="faint" style={{ textTransform: "none", letterSpacing: 0 }}>{t("insp.wholeTrack")} · 1–7</span></h4>
          <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>
            {CLASS_ORDER.map((c, i) => (
              <button key={c} className={`chip click ${box.class_name === c ? "on" : ""}`} onClick={() => editBox(box.id, { class_name: c })} title={`${i + 1}`}>
                <span className="sw" style={{ background: classColor(c) }} /> {className(c, lang)}
              </button>
            ))}
          </div>
        </div>

        <div className="section">
          <h4>{t("insp.geometry")} <span className="faint" style={{ textTransform: "none", letterSpacing: 0 }}>{t("insp.geometryHint")}</span></h4>
          <div className="geo-label">{t("insp.sizeScope")}</div>
          <div className="num-grid">
            <NumField label="L" value={box.size.x} step={0.02} onChange={(v) => updateBox(box.id, (b) => ({ size: { ...b.size, x: Math.max(0.1, v) } }))} />
            <NumField label="W" value={box.size.y} step={0.02} onChange={(v) => updateBox(box.id, (b) => ({ size: { ...b.size, y: Math.max(0.1, v) } }))} />
            <NumField label="H" value={box.size.z} step={0.02} onChange={(v) => updateBox(box.id, (b) => ({ size: { ...b.size, z: Math.max(0.1, v) } }))} />
          </div>
          <div className="geo-label" style={{ marginTop: 8 }}>
            {t(isStatic ? "insp.poseStatic" : "insp.poseFrame")}
            <span className="grow" />
            {box.track_id ? (
              <span className="seg">
                <button className={!isStatic ? "on" : ""} onClick={() => isStatic && setStatic(box.track_id!, false)}>{t("insp.dynamic")}</button>
                <button className={isStatic ? "on" : ""} title={t("tr.staticTip")} onClick={() => !isStatic && setStatic(box.track_id!, true)}>{t("insp.static")}</button>
              </span>
            ) : null}
          </div>
          <div className="num-grid">
            <NumField label="X" value={box.center.x} step={0.02} onChange={(v) => updateBox(box.id, (b) => ({ center: { ...b.center, x: v } }))} />
            <NumField label="Y" value={box.center.y} step={0.02} onChange={(v) => updateBox(box.id, (b) => ({ center: { ...b.center, y: v } }))} />
            <NumField label="Z" value={box.center.z} step={0.02} onChange={(v) => updateBox(box.id, (b) => ({ center: { ...b.center, z: v } }))} />
            <NumField label="Yaw" suffix="°" value={deg(box.yaw)} step={0.5} onChange={(v) => updateBox(box.id, { yaw: wrapAngle(rad(v)) })} />
            <NumField label="Pit" suffix="°" value={deg(box.pitch || 0)} step={0.2} onChange={(v) => updateBox(box.id, { pitch: rad(v) })} />
            <NumField label="Rol" suffix="°" value={deg(box.roll || 0)} step={0.2} onChange={(v) => updateBox(box.id, { roll: rad(v) })} />
          </div>
          {dirty && s.session?.review ? (
            <div className="card" style={{ marginTop: 10, marginBottom: 0 }}>
              {evalResult?.key === key && evalResult.result ? <EvalSummary result={evalResult.result} /> : <div className="muted row"><Loader2 size={12} className="spin" /> {t("insp.rechecking")}</div>}
            </div>
          ) : null}
        </div>

        {issues.length ? (
          <div className="section">
            <h4>{t("insp.evidence")}</h4>
            {issues.map((i) => <IssueCard key={i.id} issue={i} sid={sid} />)}
            {issueForSuggestion && !suggestionMatches ? (
              <button className="btn sm ghost" disabled={s.suggestionLoading} onClick={() => void loadSuggestion(issueForSuggestion.id)} title={t("insp.getSuggestionTip")}>
                {s.suggestionLoading ? <Loader2 size={12} className="spin" /> : <Sparkles size={12} />} {t("insp.getSuggestion")}
              </button>
            ) : null}
          </div>
        ) : null}

        {suggestionMatches ? <SuggestionsSection loading={s.suggestionLoading} options={s.suggestion!.options} /> : null}

        <div className="section">
          <h4>{t("insp.actions")}</h4>
          <div className="row" style={{ flexWrap: "wrap" }}>
            <button className="btn sm" onClick={ignore} disabled={!issues.some((i) => i.status === "pending")} title={t("act.ignoreTip")}><CircleSlash size={12} /> {t("act.ignore")}</button>
            <button className="btn sm danger" onClick={() => deleteBox(box.id)} title={t("act.delBoxTip")}><X size={12} /> {t("act.delBox")}</button>
            <button className="btn sm danger" onClick={deleteTrack} disabled={!box.track_id} title={t("act.delTrackTip")}><Trash2 size={12} /> {t("act.delTrack")}</button>
          </div>
        </div>

        <Provenance box={box} />
      </div>
    </div>
  );
}

function Provenance({ box }: { box: Box }) {
  const { t } = useI18n();
  const d = box.detection || {};
  const tr = box.tracking || {};
  return (
    <details className="section">
      <summary className="muted" style={{ cursor: "pointer" }}>{t("prov.title")}</summary>
      <dl className="kv" style={{ marginTop: 8 }}>
        <dt>{t("prov.model")}</dt><dd>{d.model_id ?? box.source_model ?? "—"}</dd>
        <dt>{t("prov.branch")}</dt><dd>{d.branch ?? "—"}</dd>
        <dt>{t("prov.origClass")}</dt><dd>{d.original_class ?? "—"}</dd>
        <dt>{t("prov.origScore")}</dt><dd>{fixed(d.original_score)}</dd>
        <dt>{t("prov.origin")}</dt><dd>{tr.origin ?? "—"}</dd>
        <dt>{t("prov.obs")}</dt><dd>{tr.observations ?? "—"}</dd>
        <dt>{t("prov.support")}</dt><dd>{tr.point_support?.points ?? "—"}</dd>
        <dt>{t("prov.motion")}</dt><dd>{box.motion_state ?? "—"}</dd>
        <dt>World</dt><dd>{box.world_center ? `${box.world_center.x.toFixed(1)}, ${box.world_center.y.toFixed(1)}, ${box.world_center.z.toFixed(1)}` : "—"}</dd>
        <dt>Box id</dt><dd className="ellipsis">{box.id}</dd>
      </dl>
    </details>
  );
}
