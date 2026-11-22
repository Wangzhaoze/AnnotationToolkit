import { useEffect, useState } from "react";
import { ArrowUp, Database, Folder, FolderOpen, FolderPlus, Loader2 } from "lucide-react";
import { api, type DatasetCatalog, type FsEntry } from "../lib/api";
import { reloadSequence, useI18n } from "../store";

type CurrentProject = { project?: { project?: { name: string; root_path: string }; dataset?: { reference?: { dataset_id?: string | null; scene_id?: string | null }; loaded_sequence_id?: string | null } } | null };

/** Open or create a project folder, then pick and load a dataset scene. */
export default function ProjectSetup({ onDone }: { onDone?: () => void }) {
  const { t } = useI18n();
  const [current, setCurrent] = useState<CurrentProject | null>(null);
  const [catalog, setCatalog] = useState<DatasetCatalog | null>(null);
  const [path, setPath] = useState("");
  const [name, setName] = useState("");
  const [entries, setEntries] = useState<FsEntry[] | null>(null);
  const [dataset, setDataset] = useState("");
  const [scene, setScene] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState("");

  const refresh = async () => {
    const [cur, cat] = await Promise.all([api.currentProject().catch(() => null), api.catalog().catch(() => null)]);
    setCurrent(cur);
    setCatalog(cat);
    const ref = cur?.project?.dataset?.reference;
    setDataset((d) => d || ref?.dataset_id || cat?.default_dataset_id || cat?.datasets[0]?.id || "");
    setScene((x) => x || ref?.scene_id || cat?.default_scene_id || "");
    if (cur?.project?.project?.root_path) setPath((p) => p || cur.project!.project!.root_path);
  };
  useEffect(() => { void refresh(); }, []);

  const run = async (what: string, fn: () => Promise<unknown>) => {
    setBusy(what);
    setError("");
    try {
      await fn();
      await refresh();
      return true;
    } catch (e) {
      setError((e as Error).message);
      return false;
    } finally {
      setBusy(null);
    }
  };
  const browse = (p: string | null) => void run("browse", async () => {
    const list = p ? await api.fsEntries(p) : await api.fsRoots();
    setEntries(list.entries.filter((e) => e.is_dir));
    if (p) setPath(p);
  });
  const parent = path.replace(/\/[^/]+\/?$/, "") || "/";

  const project = current?.project?.project;
  const loaded = current?.project?.dataset?.loaded_sequence_id;
  const scenes = catalog?.datasets.find((d) => d.id === dataset)?.scenes ?? [];
  const stop = (e: React.KeyboardEvent) => e.stopPropagation();

  return (
    <div className="setup">
      <section>
        <h4><FolderOpen size={13} /> {t("setup.project")}</h4>
        <div className="muted">{project ? <><b style={{ color: "var(--text)" }}>{project.name}</b> · <span className="mono">{project.root_path}</span></> : t("setup.noProject")}</div>
        <div className="row" style={{ marginTop: 8 }}>
          <input className="input mono grow" placeholder={t("setup.pathPlaceholder")} value={path} onChange={(e) => setPath(e.target.value)} onKeyDown={stop} />
          <button className="btn sm" onClick={() => browse(path || null)} disabled={!!busy}><Folder size={12} /> {t("setup.browse")}</button>
          <button className="btn sm primary" disabled={!path.trim() || !!busy} onClick={() => void run("open", () => api.projectOpen(path.trim()))}>
            {busy === "open" ? <Loader2 size={12} className="spin" /> : <FolderOpen size={12} />} {t("setup.open")}
          </button>
        </div>
        {entries ? (
          <div className="setup-browser">
            <button className="list-item" onClick={() => browse(parent)}><ArrowUp size={12} /> ..</button>
            {entries.map((e) => <button key={e.path} className="list-item" onClick={() => browse(e.path)}><Folder size={12} /> {e.name}</button>)}
            {!entries.length ? <div className="muted" style={{ padding: 8 }}>{t("setup.emptyFolder")}</div> : null}
          </div>
        ) : null}
        <div className="row" style={{ marginTop: 8 }}>
          <input className="input grow" placeholder={t("setup.namePlaceholder")} value={name} onChange={(e) => setName(e.target.value)} onKeyDown={stop} />
          <button className="btn sm" disabled={!name.trim() || !path.trim() || !!busy} title={t("setup.createTip")}
            onClick={() => void run("create", () => api.projectCreate(name.trim(), path.trim()))}>
            {busy === "create" ? <Loader2 size={12} className="spin" /> : <FolderPlus size={12} />} {t("setup.create")}
          </button>
        </div>
      </section>

      <section>
        <h4><Database size={13} /> {t("setup.dataset")}</h4>
        <div className="row">
          <select value={dataset} onChange={(e) => { setDataset(e.target.value); setScene(""); }} disabled={!catalog}>
            {(catalog?.datasets ?? []).map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select>
          <select value={scene} onChange={(e) => setScene(e.target.value)} disabled={!scenes.length}>
            <option value="">{t("setup.pickScene")}</option>
            {scenes.map((x) => <option key={x.id} value={x.id} disabled={!x.available} title={x.reason ?? ""}>{x.name}{x.available ? "" : ` · ${t("setup.notMounted")}`}</option>)}
          </select>
          <button className="btn sm primary" disabled={!project || !dataset || !scene || !!busy}
            onClick={() => void run("load", () => api.loadDataset(dataset, scene)).then(async (ok) => {
              if (!ok) return;
              await reloadSequence();
              onDone?.();
            })}>
            {busy === "load" ? <Loader2 size={12} className="spin" /> : <Database size={12} />} {t("setup.load")}
          </button>
        </div>
        <div className="muted" style={{ marginTop: 6, fontSize: 11.5 }}>
          {!project ? t("setup.needProject") : loaded ? t("setup.loaded", { id: loaded }) : t("setup.notLoaded")}
          {busy === "load" ? <> · {t("setup.loading")}</> : null}
        </div>
      </section>
      {error ? <div className="setup-error">{error}</div> : null}
    </div>
  );
}
