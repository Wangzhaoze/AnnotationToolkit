import { useCallback, useEffect, useRef, useState } from "react";
import { Download, FileSpreadsheet, History as HistoryIcon, Loader2, Tags, Upload } from "lucide-react";
import { api } from "../lib/api";
import type { PipelineStatus } from "../lib/types";
import { afterPublish, exportTracklist, importTracklist, toast, useI18n, useStudio } from "../store";
import { SYNC_OFF } from "../sync";

/** The scene's annotations as one tracklist CSV: export (download) and import (replaces the active annotations). */
export default function AnnotationFiles() {
  const s = useStudio();
  const { t, lang } = useI18n();
  const sid = s.sid;
  const [status, setStatus] = useState<PipelineStatus | null>(null);
  const importing = useRef(false);
  const input = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    if (!sid) return;
    const next = await api.pipeline(sid);
    setStatus(next);
    if (importing.current && next.job?.kind === "import" && next.job.status !== "running") {
      importing.current = false;
      if (next.job.status === "done") {
        toast(t("toast.imported", { file: next.job.file ?? "" }), "ok");
        // Synced windows start over when the server announces the new layer; a standalone one does it here.
        if (SYNC_OFF) await afterPublish();
      } else toast(t("toast.opFailed", { msg: next.job.error ?? next.job.status }), "error");
    }
  }, [sid, t]);

  useEffect(() => { void refresh().catch(() => undefined); }, [refresh]);
  const running = status?.job?.status === "running";
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => void refresh().catch(() => undefined), 1000);
    return () => window.clearInterval(timer);
  }, [running, refresh]);

  const choose = async (file?: File) => {
    if (!file) return;
    try {
      if (await importTracklist(file)) {
        importing.current = true;
        await refresh();
      }
    } catch (e) {
      toast(t("toast.opFailed", { msg: (e as Error).message }), "error");
    }
  };
  const job = status?.job;
  const busy = running && job?.kind === "import";
  const time = (at: string) => new Date(at).toLocaleString(lang === "zh" ? "zh-CN" : "en-GB", { dateStyle: "short", timeStyle: "short" });

  return (
    <div className="setup">
      <section>
        <h4><Tags size={12} /> {t("ann.current")}</h4>
        <dl className="kv">
          <dt>{t("ann.layer")}</dt><dd className="ellipsis">{s.session?.layers.active ?? "—"}</dd>
          <dt>{t("ann.tracks")}</dt><dd>{s.objects.length}</dd>
        </dl>
      </section>
      <section>
        <h4><FileSpreadsheet size={12} /> CSV</h4>
        <div className="row">
          <button className="btn" disabled={!sid} onClick={() => void exportTracklist()}><Download size={13} /> {t("ann.export")}</button>
          <button className="btn primary" disabled={!sid || s.mode !== "edit" || running} onClick={() => input.current?.click()}>
            {busy ? <Loader2 size={13} className="spin" /> : <Upload size={13} />} {t("ann.import")}
          </button>
          <input ref={input} type="file" accept=".csv,text/csv" hidden onChange={(e) => { void choose(e.target.files?.[0]); e.target.value = ""; }} />
          {busy && job ? <span className="mono muted">{job.done}/{job.total}</span> : null}
        </div>
        {job?.kind === "import" && job.status === "failed" ? <div className="setup-error">{job.error}</div> : null}
      </section>
      {status?.published.length ? (
        <section>
          <h4><HistoryIcon size={12} /> {t("ann.history")}</h4>
          <div className="ann-history">
            {status.published.slice().reverse().map((p) => (
              <div key={p.run_id + p.at} className="row">
                <span className="mono grow ellipsis">{p.run_id}</span>
                <span className="ellipsis" style={{ maxWidth: 220 }}>{p.file ?? t("panel.pipeline")}</span>
                <span className="faint">{time(p.at)}</span>
              </div>
            ))}
          </div>
        </section>
      ) : null}
    </div>
  );
}
