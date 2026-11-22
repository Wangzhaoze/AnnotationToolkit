import { useEffect, useMemo, useRef, useState } from "react";
import type { DockviewApi } from "dockview-react";
import { AppWindow, ArrowRight, Box, Focus, Hash, Keyboard, Languages, LayoutDashboard, ListChecks, Route, Save, SunMoon, Undo2 } from "lucide-react";
import { PANELS, applyPreset } from "./layout";
import { className, issueName } from "./lib/labels";
import { nextCase, openCase, openTrack, saveDrafts, setFrame, setView, toast, undoAction, useI18n, useStudio } from "./store";
import { openWindow, sameOriginUrl } from "./sync";

type Item = { id: string; label: string; hint?: string; icon: React.ReactNode; run: () => void };

export default function CommandPalette({ api, onClose, onHelp }: { api: DockviewApi | null; onClose: () => void; onHelp: () => void }) {
  const s = useStudio();
  const { t, lang } = useI18n();
  const [query, setQuery] = useState("");
  const [at, setAt] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => { input.current?.focus(); }, []);

  const items = useMemo<Item[]>(() => {
    const q = query.trim().toLowerCase();
    const out: Item[] = [];
    const n = Number(q.replace(/^#/, ""));
    if (q && Number.isInteger(n) && n >= 1 && n <= (s.session?.sequence.total_frames ?? 0)) {
      out.push({ id: "frame", label: t("cmd.goFrame", { n }), icon: <Hash size={14} />, run: () => setFrame(n - 1) });
    }
    if (q.length >= 2) {
      for (const tk of s.tracks.filter((x) => x.track_id.toLowerCase().includes(q)).slice(0, 8)) {
        out.push({
          id: "track-" + tk.track_id, label: t("cmd.track", { id: tk.track_id }), hint: `${className(tk.class_name, lang)} · ${tk.first + 1}–${tk.last + 1}`, icon: <Route size={14} />,
          run: () => void openTrack(tk.track_id, s.frame >= tk.first && s.frame <= tk.last ? s.frame : tk.first),
        });
      }
      for (const c of s.cases.filter((x) => `${x.track_id ?? ""} ${x.group_id ?? ""}`.toLowerCase().includes(q)).slice(0, 5)) {
        out.push({ id: "case-" + c.id, label: t("cmd.case", { id: c.track_id ?? c.group_id ?? c.id }), hint: Object.keys(c.types).map((x) => issueName(x, lang)).join(" / "), icon: <ListChecks size={14} />, run: () => void openCase(c) });
      }
    }
    const commands: Item[] = [
      { id: "next", label: t("cmd.next"), hint: "]", icon: <ArrowRight size={14} />, run: () => nextCase(1) },
      { id: "save", label: t("cmd.save"), hint: "Ctrl+S", icon: <Save size={14} />, run: () => void saveDrafts() },
      { id: "undo", label: t("cmd.undo"), hint: "Ctrl+Z", icon: <Undo2 size={14} />, run: () => void undoAction() },
      { id: "lang", label: t("cmd.lang"), hint: "Ctrl+L", icon: <Languages size={14} />, run: () => setView({ lang: lang === "zh" ? "en" : "zh" }) },
      { id: "theme", label: t("cmd.theme"), icon: <SunMoon size={14} />, run: () => setView({ theme: s.view.theme === "dark" ? "light" : "dark" }) },
      { id: "masks", label: t(s.view.masks ? "cmd.masksHide" : "cmd.masksShow"), hint: "M", icon: <Box size={14} />, run: () => setView({ masks: !s.view.masks }) },
      { id: "isolate", label: t(s.view.isolate ? "cmd.isolateOff" : "cmd.isolateOn"), hint: "H", icon: <Focus size={14} />, run: () => setView({ isolate: !s.view.isolate }) },
      { id: "window", label: t("win.openEdit"), icon: <AppWindow size={14} />, run: () => void openWindow(sameOriginUrl("edit", "dual-edit"), "studio-edit").then((ok) => ok || toast(t("win.blocked"), "error")) },
      { id: "campts", label: t(s.view.cameraPoints ? "cmd.camPtsHide" : "cmd.camPtsShow"), icon: <Box size={14} />, run: () => setView({ cameraPoints: !s.view.cameraPoints }) },
      { id: "autosave", label: t(s.view.autoSave ? "cmd.autosaveOff" : "cmd.autosaveOn"), icon: <Save size={14} />, run: () => setView({ autoSave: !s.view.autoSave }) },
      { id: "help", label: t("cmd.help"), hint: "?", icon: <Keyboard size={14} />, run: onHelp },
      ...(["review", "edit", "multi", "dual-view", "dual-edit"] as const).map((p) => ({ id: "preset-" + p, label: t("cmd.preset", { name: t(`preset.${p}`) }), icon: <LayoutDashboard size={14} />, run: () => api && applyPreset(api, p) })),
      ...Object.entries(PANELS).map(([id, def]) => ({
        id: "panel-" + id, label: t("cmd.openPanel", { name: t(def.title) }), icon: <def.icon size={14} />,
        run: () => {
          const p = api?.getPanel(id);
          if (p) p.api.setActive();
          else api?.addPanel({ id, component: id, title: t(def.title), position: { direction: "right" } });
        },
      })),
    ];
    out.push(...commands.filter((c) => !q || c.label.toLowerCase().includes(q) || c.id.includes(q)));
    return out.slice(0, 40);
  }, [query, s.tracks, s.cases, s.view, s.session, s.frame, api, onHelp, t, lang]);

  useEffect(() => { setAt(0); }, [query]);
  const run = (item?: Item) => {
    if (!item) return;
    onClose();
    item.run();
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="palette" onClick={(e) => e.stopPropagation()}>
        <input ref={input} placeholder={t("cmd.placeholder")} value={query} onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            e.stopPropagation();
            if (e.key === "Escape") onClose();
            else if (e.key === "ArrowDown") { e.preventDefault(); setAt((a) => Math.min(items.length - 1, a + 1)); }
            else if (e.key === "ArrowUp") { e.preventDefault(); setAt((a) => Math.max(0, a - 1)); }
            else if (e.key === "Enter") run(items[at]);
          }} />
        <div className="palette-list">
          {items.map((item, i) => (
            <div key={item.id} className={`palette-item ${i === at ? "on" : ""}`} onMouseEnter={() => setAt(i)} onClick={() => run(item)}>
              {item.icon}<span>{item.label}</span>{item.hint ? <span className="hint">{item.hint}</span> : null}
            </div>
          ))}
          {!items.length ? <div className="palette-item muted">{t("cmd.none")}</div> : null}
        </div>
      </div>
    </div>
  );
}
