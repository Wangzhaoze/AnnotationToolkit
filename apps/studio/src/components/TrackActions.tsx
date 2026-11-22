import { Check, CheckCheck, X } from "lucide-react";
import { confirmTrack, resolveCase, revertTrack, trackActionState, useI18n, useStudio } from "../store";

/**
 * ✓ saves the open object (every frame); ✗ takes it back to how it was when opened.
 * When the object has an open issue, "issue done" closes it; it lights up after ✓.
 */
export default function TrackActions({ labels = true }: { labels?: boolean }) {
  const s = useStudio();
  const { t } = useI18n();
  const a = trackActionState(s);
  if (!a.tid && !a.box) return null;
  return (
    <span className="track-actions">
      <button className="btn sm confirm" disabled={s.busy || !a.canConfirm} onClick={() => void confirmTrack()} title={t("act.confirmTip")}>
        <Check size={13} />{labels ? <> {t(a.pending ? "act.save" : "act.confirm")}</> : null}
      </button>
      <button className="btn sm revert" disabled={s.busy || !a.canRevert} onClick={() => void revertTrack()} title={t("act.revertTip")}>
        <X size={13} />{labels ? <> {t("act.revert")}</> : null}
      </button>
      {a.openCase ? <ResolveButton ready={a.caseReady} /> : a.doneCase ? <span className="edit-mark resolved"><CheckCheck size={12} /> {t("act.caseDone")}</span> : null}
    </span>
  );
}

/** Closes the open issue as resolved; highlighted once the object was confirmed with ✓. */
export function ResolveButton({ ready, compact = false }: { ready: boolean; compact?: boolean }) {
  const busy = useStudio((s) => s.busy);
  const { t } = useI18n();
  return (
    <button className={`btn sm resolve ${ready ? "ready" : ""}`} disabled={busy} title={t(ready ? "act.resolveReadyTip" : "act.resolveTip")}
      onPointerDown={(e) => e.stopPropagation()} onClick={(e) => { e.stopPropagation(); void resolveCase(); }}>
      <CheckCheck size={13} />{compact ? null : <> {t("act.resolve")}</>}
    </button>
  );
}
