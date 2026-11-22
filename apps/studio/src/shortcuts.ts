import { estimateYaw, fitToPoints, toLidar, boxRotation, wrapAngle, rad } from "./lib/geometry";
import { tr, type Key } from "./lib/i18n";
import { CLASS_ORDER } from "./lib/labels";
import type { Box } from "./lib/types";
import {
  addBox, apply, closeCase, confirmTrack, currentBoxes, deleteBox, editBox, focusSelection, getState, nextCase, redoAction, revertTrack, saveDrafts, select,
  setFrame, setState, setView, step, toast, togglePlay, undoAction, withLabel,
} from "./store";

export const SHORTCUTS: [string, Key][] = [
  ["Space", "sc.play"],
  ["← / →", "sc.frames"],
  ["[ / ]  ·  K / J", "sc.cases"],
  ["Ctrl+Enter", "sc.resolve"],
  ["Ctrl+I", "sc.ignoreCase"],
  ["Tab / Shift+Tab", "sc.cycle"],
  ["Esc", "sc.escape"],
  ["F", "sc.focus"],
  ["G / R", "sc.gizmo"],
  ["W A S D", "sc.nudge"],
  ["Q / E", "sc.rotate"],
  ["PgUp / PgDn", "sc.updown"],
  ["Alt + W/S · A/D · Q/E", "sc.resize"],
  ["T", "sc.fit"],
  ["Y", "sc.yaw"],
  ["X", "sc.flip"],
  ["1 – 7", "sc.class"],
  ["N", "sc.newBox"],
  ["Enter", "sc.confirm"],
  ["Ctrl+Backspace", "sc.revert"],
  ["H", "sc.isolate"],
  ["I", "sc.ignore"],
  ["Delete", "sc.delete"],
  ["Ctrl+S", "sc.save"],
  ["Ctrl+Z / Ctrl+Shift+Z", "sc.undo"],
  ["C · M · L", "sc.toggles"],
  ["Ctrl+K", "sc.palette"],
  ["Ctrl+L", "sc.lang"],
  ["?", "sc.help"],
];

function nudge(dx: number, dy: number, dz: number) {
  const s = getState();
  const b = currentBoxes(s).find((x) => x.id === s.selectedId);
  if (!b) return;
  editBox(b.id, { center: toLidar(boxRotation(b), b.center, dx, dy, dz) });
}

function resize(axis: "x" | "y" | "z", d: number) {
  const s = getState();
  if (s.selectedId) editBox(s.selectedId, (b) => ({ size: { ...b.size, [axis]: Math.max(0.1, b.size[axis] + d) } }));
}

export function newBoxAhead(): Box {
  const uid = (n: number) => Math.random().toString(36).slice(2, 2 + n);
  return { id: `studio-${uid(8)}`, class_name: "car", score: 1, center: { x: 10, y: 0, z: -1 }, size: { x: 4.4, y: 1.85, z: 1.6 }, yaw: 0, roll: 0, pitch: 0, track_id: `MAN-${uid(6)}`, source_model: "manual", source_stage: "manual" };
}

export function installShortcuts(openPalette: () => void, openHelp: () => void) {
  const handler = (e: KeyboardEvent) => {
    const target = e.target as HTMLElement;
    if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT" || target.isContentEditable)) return;
    const s = getState();
    const ctrl = e.ctrlKey || e.metaKey;
    const k = e.key;
    const fine = e.shiftKey;
    const selected = s.selectedId;
    let handled = true;
    if (ctrl && k.toLowerCase() === "k") openPalette();
    else if (ctrl && k.toLowerCase() === "s") void saveDrafts();
    else if (ctrl && k.toLowerCase() === "z" && e.shiftKey) void redoAction();
    else if (ctrl && k.toLowerCase() === "y") void redoAction();
    else if (ctrl && k.toLowerCase() === "z") void undoAction();
    else if (ctrl && k === "Enter") void closeCase("resolved");
    else if (ctrl && k.toLowerCase() === "i") void closeCase("ignored");
    else if (ctrl && k.toLowerCase() === "l") setView({ lang: s.view.lang === "zh" ? "en" : "zh" });
    else if (ctrl && k === "Backspace") void revertTrack();
    else if (ctrl) handled = false;
    else if (k === " ") togglePlay();
    else if (k === "ArrowRight") step(fine ? 10 : 1);
    else if (k === "ArrowLeft") step(fine ? -10 : -1);
    else if (k === "Home") setFrame(0);
    else if (k === "End") setFrame((s.session?.sequence.total_frames ?? 1) - 1);
    else if (k === "]" || k === "j" || k === "J") nextCase(1);
    else if (k === "[" || k === "k" || k === "K") nextCase(-1);
    else if (k === "?") openHelp();
    else if (k === "Escape") {
      if (s.preview) setState({ preview: null, previewOption: null });
      else select(null);
    } else if (k === "Tab") {
      const boxes = [...currentBoxes(s)].sort((a, b) => Math.hypot(a.center.x, a.center.y) - Math.hypot(b.center.x, b.center.y));
      if (boxes.length) {
        const at = boxes.findIndex((b) => b.id === selected);
        select(boxes[(at + (e.shiftKey ? -1 : 1) + boxes.length) % boxes.length].id, { focus: false });
      }
    } else if (k === "f" || k === "F") focusSelection();
    else if (k === "g" || k === "G") setState({ gizmo: s.gizmo === "translate" ? null : "translate" });
    else if (k === "c" || k === "C") setView({ colorBy: s.view.colorBy === "evidence" ? "class" : s.view.colorBy === "class" ? "track" : "evidence" });
    else if (k === "m" || k === "M") setView({ masks: !s.view.masks });
    else if (k === "l" || k === "L") setView({ labels: s.view.labels === "selected" ? "issues" : s.view.labels === "issues" ? "all" : "selected" });
    else if (k === "h" || k === "H") setView({ isolate: !s.view.isolate });
    else if (k === "n" || k === "N") addBox(newBoxAhead());
    else if (k === "Enter" && s.selectedTrack) void confirmTrack();
    else if (!selected) handled = false;
    // ---- box edits below require a selection
    else if (e.altKey && (k === "w" || k === "W")) resize("x", fine ? 0.02 : 0.1);
    else if (e.altKey && (k === "s" || k === "S")) resize("x", fine ? -0.02 : -0.1);
    else if (e.altKey && (k === "d" || k === "D")) resize("y", fine ? 0.02 : 0.05);
    else if (e.altKey && (k === "a" || k === "A")) resize("y", fine ? -0.02 : -0.05);
    else if (e.altKey && (k === "e" || k === "E")) resize("z", fine ? 0.02 : 0.05);
    else if (e.altKey && (k === "q" || k === "Q")) resize("z", fine ? -0.02 : -0.05);
    else if (k === "r" || k === "R") setState({ gizmo: s.gizmo === "rotate" ? null : "rotate" });
    else if (k === "w" || k === "W") nudge(fine ? 0.02 : 0.1, 0, 0);
    else if (k === "s" || k === "S") nudge(fine ? -0.02 : -0.1, 0, 0);
    else if (k === "a" || k === "A") nudge(0, fine ? 0.02 : 0.1, 0);
    else if (k === "d" || k === "D") nudge(0, fine ? -0.02 : -0.1, 0);
    else if (k === "PageUp") nudge(0, 0, fine ? 0.01 : 0.05);
    else if (k === "PageDown") nudge(0, 0, fine ? -0.01 : -0.05);
    else if (k === "q" || k === "Q") editBox(selected, (b) => ({ yaw: wrapAngle(b.yaw + rad(fine ? 0.5 : 2)) }));
    else if (k === "e" || k === "E") editBox(selected, (b) => ({ yaw: wrapAngle(b.yaw - rad(fine ? 0.5 : 2)) }));
    else if (k === "x" || k === "X") editBox(selected, (b) => ({ yaw: wrapAngle(b.yaw + Math.PI) }));
    else if (k === "t" || k === "T") {
      const b = currentBoxes(s).find((x) => x.id === selected);
      const fit = b && s.data.points ? fitToPoints(b, s.data.points, "tight") : null;
      if (fit) editBox(selected, { center: fit.center, size: fit.size });
      else toast(tr("toast.fitFail"), "error");
    } else if (k === "y" || k === "Y") {
      const b = currentBoxes(s).find((x) => x.id === selected);
      const yaw = b && s.data.points ? estimateYaw(b, s.data.points) : null;
      if (yaw != null) editBox(selected, { yaw });
      else toast(tr("toast.yawFail"), "error");
    } else if (/^[1-7]$/.test(k)) editBox(selected, { class_name: CLASS_ORDER[Number(k) - 1] });
    else if (k === "i" || k === "I") {
      const issues = s.data.issues.filter((i) => i.status === "pending" && i.annotation_id === selected).map((i) => i.id);
      if (issues.length) void apply(withLabel("label.ignoreIssues", undefined, { kind: "ignore", decision: "ignored", issue_ids: issues }));
    } else if (k === "Delete" || k === "Backspace") {
      const b = currentBoxes(s).find((x) => x.id === selected);
      if (e.shiftKey && b?.track_id) {
        if (window.confirm(tr("confirm.deleteTrack", { id: b.track_id }))) void apply(withLabel("label.deleteTrack", { id: b.track_id }, { kind: "delete_track", track_ops: [{ op: "delete", track_id: b.track_id }], resolve_tracks: [b.track_id] }));
      } else deleteBox(selected);
    } else handled = false;
    if (handled) {
      e.preventDefault();
      e.stopPropagation();
    }
  };
  window.addEventListener("keydown", handler, true);
  return () => window.removeEventListener("keydown", handler, true);
}
