import type { ComponentType } from "react";
import type { DockviewApi } from "dockview-react";
import { Bot, Box, Camera, History, LayoutDashboard, ListTree, Map as MapIcon, PenTool, Radar, Workflow, type LucideIcon } from "lucide-react";
import Viewport3D from "./panels/Viewport3D";
import CameraView from "./panels/CameraView";
import BoxEditor from "./panels/BoxEditor";
import TrackList from "./panels/TrackList";
import HistoryPanel from "./panels/HistoryPanel";
import AutomationPanel from "./panels/AutomationPanel";
import PipelinePanel from "./panels/PipelinePanel";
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
  tracks: { title: "panel.tracks", icon: ListTree, component: TrackList },
  history: { title: "panel.history", icon: History, component: HistoryPanel },
  automation: { title: "panel.automation", icon: Bot, component: AutomationPanel },
  pipeline: { title: "panel.pipeline", icon: Workflow, component: PipelinePanel },
  radar: { title: "panel.radar", icon: Radar, component: RadarView },
  timeline: { title: "panel.timeline", icon: LayoutDashboard, component: Timeline },
};

/** Each window (``?win=``) keeps its own layout, so two monitors can show different panels. */
// v6: the track detail lives in the track list (no detail panel).
export const LAYOUT_KEY = `studio.layout.v6.${WINDOW_NAME}`;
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
    add(api, "tracks", { direction: "right" });
    add(api, "timeline", { direction: "below" });
    api.getPanel("tracks")?.group.api.setSize({ width: 400 });
  } else if (preset === "edit") {
    add(api, "editor");
    add(api, "tracks", { direction: "left" });
    add(api, "camera", { referencePanel: "editor", direction: "below" });
    add(api, "viewport", { referencePanel: "camera", direction: "within" });
    add(api, "timeline", { direction: "below" });
    api.getPanel("camera")?.api.setActive();
    api.getPanel("tracks")?.group.api.setSize({ width: 440 });
  } else if (preset === "dual-view") {
    // Monitor 1: look at the scene (LiDAR, BEV, camera); edit on monitor 2.
    add(api, "viewport");
    add(api, "bev", { referencePanel: "viewport", direction: "right" });
    add(api, "camera", { referencePanel: "viewport", direction: "below" });
    add(api, "radar", { referencePanel: "camera", direction: "right" });
    add(api, "timeline", { direction: "below" });
    api.getPanel("bev")?.group.api.setSize({ width: 560 });
  } else if (preset === "dual-edit") {
    // Monitor 2: the track list (each object unfolds its detail), the three-view with the camera, and the pipeline.
    add(api, "editor");
    add(api, "tracks", { direction: "left" });
    add(api, "history", { referencePanel: "tracks", direction: "within" });
    add(api, "camera", { referencePanel: "editor", direction: "below" });
    add(api, "pipeline", { direction: "right" });
    add(api, "automation", { referencePanel: "pipeline", direction: "within" });
    add(api, "timeline", { direction: "below" });
    api.getPanel("tracks")?.api.setActive();
    api.getPanel("pipeline")?.api.setActive();
    api.getPanel("tracks")?.group.api.setSize({ width: 440 });
    api.getPanel("pipeline")?.group.api.setSize({ width: 380 });
  } else {
    add(api, "viewport");
    add(api, "camera", { referencePanel: "viewport", direction: "below" });
    add(api, "editor", { referencePanel: "camera", direction: "right" });
    add(api, "tracks", { direction: "left" });
    add(api, "history", { referencePanel: "tracks", direction: "within" });
    add(api, "pipeline", { direction: "right" });
    add(api, "automation", { referencePanel: "pipeline", direction: "within" });
    add(api, "timeline", { direction: "below" });
    api.getPanel("tracks")?.api.setActive();
    api.getPanel("pipeline")?.api.setActive();
    api.getPanel("tracks")?.group.api.setSize({ width: 420 });
    api.getPanel("pipeline")?.group.api.setSize({ width: 380 });
  }
  api.getPanel("timeline")?.group.api.setSize({ height: 112 });
}

export function openPanel(api: DockviewApi | null, id: string) {
  if (!api) return;
  const existing = api.getPanel(id);
  if (existing) return existing.api.setActive();
  const anchor = id === "bev" || id === "radar" ? "viewport" : id === "editor" ? "camera" : id === "history" ? "tracks"
    : id === "automation" ? "pipeline" : id === "pipeline" ? "automation" : null;
  const ref = anchor && api.getPanel(anchor) ? anchor : null;
  add(api, id, ref ? { referencePanel: ref, direction: id === "bev" || id === "radar" || id === "editor" ? "right" : "within" }
    : { direction: id === "timeline" ? "below" : id === "tracks" ? "left" : "right" });
}

