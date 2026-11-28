import type { Lang } from "./i18n";
import { CATEGORY_COLORS, ROLE_COLORS, className, classColor } from "./labels";
import type { Box, FrameIssue } from "./types";

export type BoxState = { problem: boolean; lidar: boolean; supported: boolean; manual: boolean; accepted: boolean; stale: boolean; decided: boolean };
export type EditMark = "new" | "edited" | "saved" | "accepted" | null;

export function boxStates(boxes: Box[], issues: FrameIssue[]): Map<string, BoxState> {
  const map = new Map<string, BoxState>();
  for (const b of boxes) {
    map.set(b.id, {
      problem: false, lidar: false, supported: false, decided: false, stale: false,
      manual: b.source_model === "manual" || b.source_stage === "manual",
      accepted: b.tracking?.review_status === "manual_accepted",
    });
  }
  const byTrack = new Map<string, string[]>();
  for (const b of boxes) if (b.track_id) byTrack.set(b.track_id, [...(byTrack.get(b.track_id) || []), b.id]);
  for (const i of issues) {
    const ids = i.annotation_id ? [i.annotation_id] : i.source === "lidar" && i.track_id ? byTrack.get(i.track_id) || [] : [];
    for (const id of ids) {
      const s = map.get(id);
      if (!s) continue;
      if (i.status !== "pending") s.decided = true;
      else if (i.category === "problem") s[i.source === "lidar" ? "lidar" : "problem"] = true;
      else if (i.category === "supported") s.supported = true;
      if (i.stale) s.stale = true;
    }
  }
  return map;
}

function hashColor(text: string) {
  let h = 0;
  for (let i = 0; i < text.length; i++) h = (h * 31 + text.charCodeAt(i)) >>> 0;
  return `hsl(${h % 360}, 70%, 62%)`;
}

/**
 * Colour of a box, the same in every view: the selection is always white,
 * unsaved new boxes and edits are amber, then the chosen colouring mode.
 */
export function boxColor(b: Box, state: BoxState | undefined, mode: "class" | "evidence" | "track", selected = false, mark: EditMark = null): string {
  if (selected) return ROLE_COLORS.focus;
  if (mark === "new" || mark === "edited") return ROLE_COLORS.draft;
  if (mode === "class") return classColor(b.class_name);
  if (mode === "track") return b.track_id ? hashColor(b.track_id) : "#9aa6b8";
  if (!state) return classColor(b.class_name);
  if (state.problem) return CATEGORY_COLORS.problem;
  if (state.lidar) return CATEGORY_COLORS.lidar;
  if (state.manual) return ROLE_COLORS.saved;
  if (state.accepted) return CATEGORY_COLORS.decided;
  if (state.supported) return CATEGORY_COLORS.supported;
  return classColor(b.class_name);
}

export function hasAttention(state?: BoxState) {
  return !!state && (state.problem || state.lidar);
}

/** ＋ unsaved new box, ✎ unsaved edit, ✓ saved / accepted. */
export function markGlyph(mark: EditMark) {
  return mark === "new" ? "＋ " : mark === "edited" ? "✎ " : mark ? "✓ " : "";
}

export function boxLabelText(b: Box, lang: Lang, mark: EditMark = null) {
  return `${markGlyph(mark)}${b.track_id ?? b.id} · ${className(b.class_name, lang)}`;
}

export function boxLabelHtml(b: Box, lang: Lang, mark: EditMark = null) {
  const score = b.score != null && b.source_stage !== "manual" && b.source_stage !== "static_fill" && b.source_model !== "manual" ? " · " + b.score.toFixed(2) : "";
  return `${markGlyph(mark)}${b.track_id ?? b.id}<small>${className(b.class_name, lang)}${score}</small>`;
}

/** Other objects while a track is open: faint, unlabelled, still clickable. */
export const FADED = { color: "#5c6678", width: 1, opacity: 0.35 };
