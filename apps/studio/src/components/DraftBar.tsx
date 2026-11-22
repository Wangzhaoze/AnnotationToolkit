import { Check, Undo2, X } from "lucide-react";
import { discardDrafts, pendingCount, saveDrafts, undoAction, useI18n, useStudio } from "../store";

/** Always-visible save / undo for unsaved edits (also in the top bar and via Ctrl+S / Ctrl+Z). */
export default function DraftBar({ floating = true }: { floating?: boolean }) {
  const { t } = useI18n();
  const changes = useStudio((s) => pendingCount(s));
  const undoDepth = useStudio((s) => s.undoStack.length);
  if (!changes) return null;
  return (
    <div className={`draft-bar ${floating ? "floating" : ""}`}>
      <span className="draft-count">{t("draft.count", { n: changes })}</span>
      <button className="btn sm primary" onClick={() => void saveDrafts()} title={t("top.saveTip")}><Check size={13} /> {t("draft.save")} <span className="kbd">Ctrl S</span></button>
      <button className="btn sm" disabled={!undoDepth} onClick={() => void undoAction()} title={t("top.undo")}><Undo2 size={13} /> {t("draft.undo")} <span className="kbd">Ctrl Z</span></button>
      <button className="btn sm ghost danger" onClick={() => window.confirm(t("draft.discardConfirm")) && discardDrafts()}><X size={13} /> {t("draft.discard")}</button>
    </div>
  );
}
