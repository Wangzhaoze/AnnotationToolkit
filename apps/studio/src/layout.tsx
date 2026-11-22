import type { ComponentType } from "react";
import type { DockviewApi } from "dockview-react";
import { Bot, Box, Camera, History, Info, LayoutDashboard, ListChecks, Map as MapIcon, PenTool, Radar, Route, type LucideIcon } from "lucide-react";
import Viewport3D from "./panels/Viewport3D";
import CameraView from "./panels/CameraView";
import BoxEditor from "./panels/BoxEditor";
import Inspector from "./panels/Inspector";
import CaseQueue from "./panels/CaseQueue";
import TrackPanel from "./panels/TrackPanel";
import HistoryPanel from "./panels/HistoryPanel";
import AutomationPanel from "./panels/AutomationPanel";
import RadarView from "./panels/RadarView";
import Timeline from "./panels/Timeline";
import { tr, type Key } from "./lib/i18n";
import { WINDOW_NAME } from "./sync";

type PanelDef = { title: Key; icon: LucideIcon; component: ComponentType };
export const PANELS: Record<string, PanelDef> = {
  viewport: { title: "panel.viewport", icon: Box, component: () => <Viewport3D /> },
  bev: { title: "panel.bev", icon: MapIcon, component: () => <Viewport3D initialMode="top" /> },
  camera: { title: "panel.camera", icon: Camera, component: CameraView },
  editor: { title: "panel.editor", icon: PenTool, component: BoxEditor },
  inspector: { title: "panel.inspector", icon: Info, component: Inspector },
  cases: { title: "panel.cases", icon: ListChecks, component: CaseQueue },
  tracks: { title: "panel.tracks", icon: Route, component: TrackPanel },
  history: { title: "panel.history", icon: History, component: HistoryPanel },
  automation: { title: "panel.automation", icon: Bot, component: AutomationPanel },
  radar: { title: "panel.radar", icon: Radar, component: RadarView },
  timeline: { title: "panel.timeline", icon: LayoutDashboard, component: Timeline },
};

/** Each window (``?win=``) keeps its own layout, so two monitors can show different panels. */
export const LAYOUT_KEY = `studio.layout.v4.${WINDOW_NAME}`;
export const PRESETS = ["review", "edit", "multi", "dual-view", "dual-edit"] as const;
export type Preset = (typeof PRESETS)[number];
export const isPreset = (p: string | null): p is Preset => !!p && (PRESETS as readonly string[]).includes(p);

export function add(api: DockviewApi, id: string, position?: Record<string, unknown>) {
  if (api.getPanel(id)) return api.getPanel(id)!;
  // Tabs render the title from PANELS in the active language; this is only the initial value.
  return api.addPanel({ id, component: id, title: tr(PANELS[id].title), position: position as never });
}

export function applyPreset(api: DockviewApi, preset: Preset) {
  api.clear();
  if (preset === "multi") {
    add(api, "viewport");
    add(api, "bev", { referencePanel: "viewport", direction: "right" });
    add(api, "camera", { referencePanel: "viewport", direction: "below" });
    add(api, "radar", { referencePanel: "camera", direction: "right" });
    add(api, "inspector", { direction: "right" });
    add(api, "cases", { referencePanel: "inspector", direction: "within" });
    add(api, "timeline", { direction: "below" });
    api.getPanel("inspector")?.api.setActive();
    api.getPanel("inspector")?.group.api.setSize({ width: 340 });
  } else if (preset === "edit") {
    add(api, "viewport");
    add(api, "editor", { referencePanel: "viewport", direction: "right" });
    add(api, "camera", { referencePanel: "editor", direction: "below" });
    add(api, "inspector", { direction: "right" });
    add(api, "tracks", { referencePanel: "inspector", direction: "below" });
    add(api, "timeline", { direction: "below" });
    api.getPanel("inspector")?.group.api.setSize({ width: 340 });
    api.getPanel("editor")?.group.api.setSize({ width: 520 });
  } else if (preset === "dual-view") {
    // Monitor 1: look at the scene (LiDAR, BEV, camera); edit on monitor 2.
    add(api, "viewport");
    add(api, "bev", { referencePanel: "viewport", direction: "right" });
    add(api, "camera", { referencePanel: "viewport", direction: "below" });
    add(api, "radar", { referencePanel: "camera", direction: "right" });
    add(api, "timeline", { direction: "below" });
    api.getPanel("bev")?.group.api.setSize({ width: 560 });
  } else if (preset === "dual-edit") {
    // Monitor 2: queue, track, three-view and inspector.
    add(api, "editor");
    add(api, "cases", { direction: "left" });
    add(api, "tracks", { referencePanel: "cases", direction: "below" });
    add(api, "history", { referencePanel: "tracks", direction: "within" });
    add(api, "inspector", { direction: "right" });
    add(api, "automation", { referencePanel: "inspector", direction: "within" });
    add(api, "camera", { referencePanel: "editor", direction: "below" });
    add(api, "timeline", { direction: "below" });
    api.getPanel("tracks")?.api.setActive();
    api.getPanel("inspector")?.api.setActive();
    api.getPanel("cases")?.group.api.setSize({ width: 380 });
    api.getPanel("inspector")?.group.api.setSize({ width: 360 });
  } else {
    add(api, "viewport");
    add(api, "camera", { referencePanel: "viewport", direction: "below" });
    add(api, "cases", { direction: "left" });
    add(api, "tracks", { referencePanel: "cases", direction: "below" });
    add(api, "history", { referencePanel: "tracks", direction: "within" });
    add(api, "inspector", { direction: "right" });
    add(api, "automation", { referencePanel: "inspector", direction: "within" });
    add(api, "editor", { referencePanel: "inspector", direction: "below" });
    add(api, "timeline", { direction: "below" });
    api.getPanel("tracks")?.api.setActive();
    api.getPanel("inspector")?.api.setActive();
    api.getPanel("cases")?.group.api.setSize({ width: 340 });
    api.getPanel("inspector")?.group.api.setSize({ width: 350 });
    api.getPanel("editor")?.group.api.setSize({ height: 340 });
  }
  api.getPanel("timeline")?.group.api.setSize({ height: 112 });
}

export function openPanel(api: DockviewApi | null, id: string) {
  if (!api) return;
  const existing = api.getPanel(id);
  if (existing) return existing.api.setActive();
  const anchor = id === "bev" || id === "radar" ? "viewport" : id === "editor" ? "inspector" : ["tracks", "history", "cases"].includes(id) ? "cases" : ["automation"].includes(id) ? "inspector" : null;
  const ref = anchor && api.getPanel(anchor) ? anchor : null;
  add(api, id, ref ? { referencePanel: ref, direction: id === "bev" || id === "radar" ? "right" : id === "editor" ? "below" : "within" } : { direction: id === "timeline" ? "below" : "right" });
}

