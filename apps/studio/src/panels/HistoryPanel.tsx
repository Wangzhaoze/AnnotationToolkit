import { Redo2, RefreshCw, Undo2 } from "lucide-react";
import type { Key } from "../lib/i18n";
import { discardDrafts, dirtyFrames, historyLabel, redoAction, refreshAggregates, saveDrafts, setFrame, undoAction, useI18n, useStudio } from "../store";

const KINDS = ["edit", "apply_suggestion", "add_box", "add_track", "delete_track", "accept", "ignore", "resolve", "set_class", "set_size", "interpolate", "merge_track", "delete_box", "correct_box"];

export default function HistoryPanel() {
  const s = useStudio();
  const { t, lang } = useI18n();
  const drafts = dirtyFrames(s);
  const kindName = (kind: string) => (KINDS.includes(kind) ? t(`kind.${kind}` as Key) : kind);
  return (
    <div className="panel">
      <div className="panel-toolbar">
        <button className="btn sm" onClick={() => void undoAction()} title="Ctrl+Z"><Undo2 size={13} /> {t("h.undo")}</button>
        <button className="btn sm" onClick={() => void redoAction()} disabled={!s.redoStack.length} title="Ctrl+Shift+Z"><Redo2 size={13} /> {t("h.redo")}</button>
        <span className="grow" />
        <button className="btn icon sm ghost" onClick={() => void refreshAggregates()} title={t("common.refresh")}><RefreshCw size={13} /></button>
      </div>
      {drafts.length ? (
        <div className="section">
          <h4>{t("h.drafts")}</h4>
          <div className="row" style={{ flexWrap: "wrap" }}>
            {drafts.map((f) => <button key={f} className="chip click" onClick={() => setFrame(f)}>{t("h.frameN", { n: f + 1 })}</button>)}
          </div>
          <div className="row" style={{ marginTop: 8 }}>
            <button className="btn sm primary" onClick={() => void saveDrafts()}>{t("h.saveAll")}</button>
            <button className="btn sm danger" onClick={() => window.confirm(t("draft.discardConfirm")) && discardDrafts()}>{t("draft.discard")}</button>
          </div>
        </div>
      ) : null}
      <div className="panel-body">
        {!s.history.length ? <div className="empty">{t("h.empty")}</div> : null}
        {s.history.map((h) => {
          const undone = h.status === "undone";
          const range = h.frames.length ? `${h.frames[0] + 1}${h.frames.length > 1 ? `–${h.frames[h.frames.length - 1] + 1} (${h.frames.length})` : ""}` : "";
          return (
            <div key={h.id} className="list-item" style={{ opacity: undone ? 0.5 : 1, cursor: h.frames.length ? "pointer" : "default" }} onClick={() => h.frames.length && setFrame(h.frames[0])}>
              <div className="title">
                <span className="chip" style={{ color: h.source === "review" ? "var(--warn)" : "var(--accent)" }}>{h.source === "review" ? "Camera Review" : kindName(h.kind)}</span>
                <span className="ellipsis grow" style={{ textDecoration: undone ? "line-through" : "none" }}>{historyLabel(h, lang)}</span>
                {h.source === "studio" ? (
                  undone ? (
                    <button className="btn icon sm ghost" title={t("h.redo")} onClick={(e) => { e.stopPropagation(); void redoAction(h.id); }}><Redo2 size={13} /></button>
                  ) : (
                    <button className="btn icon sm ghost" title={t("h.undo")} onClick={(e) => { e.stopPropagation(); void undoAction(h.id); }}><Undo2 size={13} /></button>
                  )
                ) : !undone ? (
                  <button className="btn icon sm ghost" title={t("h.undoReview")} onClick={(e) => { e.stopPropagation(); void undoAction(h.id); }}><Undo2 size={13} /></button>
                ) : null}
              </div>
              <div className="meta muted mono" style={{ fontSize: 11 }}>
                {new Date(h.created).toLocaleString(lang === "zh" ? "zh-CN" : "en-GB")}
                {range ? ` · ${t("q.frames", { range })}` : ""}
                {h.boxes ? ` · ${t("v3d.boxes", { n: h.boxes })}` : ""}{h.issues ? ` · ${t("h.issues", { n: h.issues })}` : ""}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
