import { create } from "zustand";
import { api } from "./lib/api";
import { boxToWorld, changedFields, pose, worldToBox } from "./lib/geometry";
import { bindLanguage, both, defaultLang, tr, translate, useT, type Key, type Lang, type Vars } from "./lib/i18n";
import { className, localize } from "./lib/labels";
import type {
  Box, Calibration, Case, EditOp, EditRequest, FrameIssue, HistoryItem, Instance, IssueDetail, Overview, Session, Suggestion, SuggestionOption, TimelineFrame,
  TrackDetail, TrackObject, TrackSummary, Vec3,
} from "./lib/types";
import { WINDOW_ID, firstSnapshot, peersShow, sendInvalidate, sendPatch, sendReady, startSync } from "./sync";

export type ViewSettings = {
  colorBy: "class" | "evidence" | "track";
  pointColor: "height" | "intensity" | "distance";
  pointSize: number;
  labels: "selected" | "issues" | "all";
  masks: boolean;
  cameraPoints: boolean;
  trajectory: boolean;
  proposals: boolean;
  issueMarkers: boolean;
  ghosts: boolean;
  /** Fade every other object while a track is open. */
  isolate: boolean;
  /** Save an object's changes when another object is opened. */
  autoSave: boolean;
  theme: "dark" | "light";
  lang: Lang;
};

export type Toast = { id: number; text: string; kind: "info" | "ok" | "error"; action?: { label: string; run: () => void } };

type FrameData = {
  frame: number;
  boxes: Box[];
  layer: string | null;
  issues: FrameIssue[];
  calibration: Calibration | null;
  points: Float32Array | null;
  /** Camera frame, loaded with the LiDAR so both views change together. */
  image: ImageBitmap | null;
  /** SAM3 instances with mask outlines of this camera frame (drawn by the camera view). */
  instances: Instance[] | null;
  loading: boolean;
  error?: string;
};

/** Unsaved change of one box in one frame: ``base`` null is a new box, ``box`` null a deleted one. */
export type BoxEdit = { base: Box | null; box: Box | null };
type WorldPose = { w: [number, number, number]; q: [number, number, number, number] };
/**
 * A static object: one map-frame pose for every frame. ``fill`` lists the frames without
 * a box where the object would be seen (in range, returns inside); it gets a box there too.
 */
export type StaticPin = WorldPose & {
  static: true; size?: Vec3; class_name?: string;
  fill?: number[]; overlaps?: Record<string, number[]>; hidden?: number; spanLoading?: boolean; spanError?: string;
};
/**
 * Unsaved change of a whole track. One track is one object, so class and size hold
 * in every frame; a static object keeps one map-frame pose and no longer moves.
 */
export type TrackEdit = { class_name?: string; size?: Vec3; motion?: StaticPin | { static: false } };
/** Box created for a missing object when its case is opened; dropped if left untouched. */
type Candidate = { id: string; frame: number; track: string; caseId: string; initial: Box };
type Snapshot = { frame: number; drafts: Record<number, Record<string, BoxEdit>>; trackEdits: Record<string, TrackEdit> };

export type Mode = "view" | "edit";

interface State {
  /** View mode shows the latest annotations; only edit mode changes them. */
  mode: Mode;
  status: "loading" | "ready" | "error";
  error?: string;
  /** No dataset is loaded in the API: the project / dataset setup is shown. */
  needsProject: boolean;
  sid: string | null;
  session: Session | null;
  timeline: TimelineFrame[];
  overview: Overview | null;
  poses: Float32Array | null;
  /** Camera-seen objects without a box (missed detections). */
  cases: Case[];
  /** Every track with motion and open / resolved problems (the track list). */
  objects: TrackObject[];
  tracks: TrackSummary[];
  frame: number;
  playing: boolean;
  playOwner: string | null;
  speed: number;
  data: FrameData;
  drafts: Record<number, Record<string, BoxEdit>>;
  trackEdits: Record<string, TrackEdit>;
  candidate: Candidate | null;
  undoStack: Snapshot[];
  /** Track being edited and the actions saved for it since it was opened (what ✗ reverts). */
  editSession: { track: string; actions: string[] } | null;
  /** Open case whose object was just confirmed (✓): its "issue done" button is highlighted. */
  doneReady: string | null;
  selectedId: string | null;
  selectedTrack: string | null;
  hoverId: string | null;
  activeCase: Case | null;
  activeIssue: IssueDetail | null;
  suggestion: Suggestion | null;
  suggestionLoading: boolean;
  preview: Box | null;
  previewOption: SuggestionOption | null;
  proposals: Record<number, Box[]>;
  trackDetail: TrackDetail | null;
  history: HistoryItem[];
  redoStack: string[];
  view: ViewSettings;
  toasts: Toast[];
  busy: boolean;
  focusTick: number;
  gizmo: "translate" | "rotate" | null;
  peers: { id: string; name: string }[];
}

const loadView = (): ViewSettings => {
  const defaults: ViewSettings = {
    colorBy: "evidence", pointColor: "height", pointSize: 2.2, labels: "issues", masks: true, cameraPoints: false, trajectory: true,
    proposals: true, issueMarkers: true, ghosts: true, isolate: true, autoSave: true, theme: "dark", lang: defaultLang(),
  };
  try {
    return { ...defaults, ...JSON.parse(localStorage.getItem("studio.view") || "{}") };
  } catch {
    return defaults;
  }
};

// ------------------------------------------------------------------ caches
const cache = new Map<string, Promise<unknown>>();
const LIDAR_LIMIT = 40;
const lidarKeys: string[] = [];
function cached<T>(key: string, load: () => Promise<T>): Promise<T> {
  if (!cache.has(key)) {
    const p = load().catch((e) => {
      cache.delete(key);
      throw e;
    });
    cache.set(key, p);
    if (key.startsWith("lidar:")) {
      lidarKeys.push(key);
      while (lidarKeys.length > LIDAR_LIMIT) cache.delete(lidarKeys.shift()!);
    }
  }
  return cache.get(key) as Promise<T>;
}
const invalidate = (frames: number[]) => frames.forEach((f) => { cache.delete(`boxes:${f}`); cache.delete(`issues:${f}`); });
const invalidateAnnotations = () => [...cache.keys()].filter((k) => k.startsWith("boxes:") || k.startsWith("issues:")).forEach((k) => cache.delete(k));

let toastId = 0;
let refreshTimer: number | undefined;
let loadToken = 0;

export const useStudio = create<State>(() => ({
  mode: "view",
  status: "loading",
  objects: [],
  needsProject: false,
  sid: null,
  session: null,
  timeline: [],
  overview: null,
  poses: null,
  cases: [],
  tracks: [],
  frame: 0,
  playing: false,
  playOwner: null,
  speed: 1,
  data: { frame: -1, boxes: [], layer: null, issues: [], calibration: null, points: null, image: null, instances: null, loading: true },
  drafts: {},
  trackEdits: {},
  candidate: null,
  undoStack: [],
  editSession: null,
  doneReady: null,
  selectedId: null,
  selectedTrack: null,
  hoverId: null,
  activeCase: null,
  activeIssue: null,
  suggestion: null,
  suggestionLoading: false,
  preview: null,
  previewOption: null,
  proposals: {},
  trackDetail: null,
  history: [],
  redoStack: [],
  view: loadView(),
  toasts: [],
  busy: false,
  focusTick: 0,
  gizmo: "translate",
  peers: [],
}));

const get = useStudio.getState;
const set = useStudio.setState;
bindLanguage(() => get().view.lang);

/** Translator bound to the active UI language; components re-render when it changes. */
export function useI18n() {
  const lang = useStudio((s) => s.view.lang);
  return { t: useT(lang), lang };
}

// ------------------------------------------------------------ window sync
// Everything a user can see or change is mirrored to the other Studio windows; frame
// data, toasts and the peer list stay per window.
const SHARED = [
  "mode", "objects", "frame", "playing", "playOwner", "speed", "selectedId", "selectedTrack", "activeCase", "activeIssue", "suggestion", "suggestionLoading",
  "preview", "previewOption", "drafts", "trackEdits", "candidate", "undoStack", "redoStack", "editSession", "doneReady", "view", "focusTick", "gizmo",
  "cases", "overview", "history", "tracks", "trackDetail", "proposals", "busy",
] as const satisfies readonly (keyof State)[];

let applyingRemote = false;
useStudio.subscribe((state, prev) => {
  if (applyingRemote) return;
  let patch: Record<string, unknown> | null = null;
  for (const k of SHARED) if (state[k] !== prev[k]) (patch ??= {})[k] = state[k];
  if (patch) sendPatch(patch);
});

startSync({
  snapshot: () => Object.fromEntries(SHARED.map((k) => [k, get()[k]])),
  apply: (patch, kind) => {
    const before = get().frame;
    applyingRemote = true;
    try {
      set(patch as Partial<State>);
    } finally {
      applyingRemote = false;
    }
    const s = get();
    if (!s.sid) return; // still starting: init picks the shared frame up
    if (kind === "snapshot" || s.frame !== before) {
      void loadFrame(s.frame);
      prefetch(s.frame, s.playing ? 6 : 2);
    }
  },
  invalidate: (frames) => {
    if (frames) invalidate(frames);
    else {
      invalidateAnnotations();
      void followSequence();
      void refreshSession();
    }
    const s = get();
    if (s.sid && (!frames || frames.includes(s.frame))) void loadFrame(s.frame);
  },
  peersChanged: (peers) => set({ peers }),
  peerLeft: (id) => {
    if (get().playOwner === id) set({ playing: false, playOwner: null });
  },
  published: (sid) => {
    if (get().sid === sid) void afterPublish(false);
  },
});

/** Drop cached frames after a server write, here and in the other windows. */
function afterWrite(frames: number[] | null) {
  if (frames) invalidate(frames);
  else invalidateAnnotations();
  sendInvalidate(frames);
}

// ---------------------------------------------------------------- selectors
function overlay(b: Box, te: TrackEdit | undefined, T: number[] | null): Box {
  if (!te) return b;
  const out: Box = { ...b };
  if (te.class_name) out.class_name = te.class_name;
  if (te.size) out.size = te.size;
  if (te.motion) {
    out.motion_state = te.motion.static ? "static" : "dynamic";
    if (te.motion.static && T) Object.assign(out, worldToBox(T, te.motion.w, te.motion.q));
  }
  return out;
}

/** Boxes a static object gets in frames where it is seen but has no box yet. */
function filledBoxes(s: State, f: number, T: number[], edits: Record<string, BoxEdit> | undefined): Box[] {
  const out: Box[] = [];
  for (const [tid, te] of Object.entries(s.trackEdits)) {
    const m = te.motion;
    if (!m?.static || !m.fill?.includes(f)) continue;
    const taken = s.data.boxes.some((b) => b.track_id === tid) || Object.values(edits ?? {}).some((e) => (e.box ?? e.base)?.track_id === tid);
    const size = te.size ?? m.size;
    if (taken || !size) continue;
    out.push({
      id: filledId(tid, f), class_name: te.class_name ?? m.class_name ?? "car", score: 1, size, ...worldToBox(T, m.w, m.q),
      track_id: tid, source_model: "manual", source_stage: "static_fill", motion_state: "static",
    });
  }
  return out;
}

export const filledId = (tid: string, f: number) => `${tid}-studio-${String(f).padStart(6, "0")}`;

let memo: { key: unknown[]; out: Box[] } | null = null;
/** Boxes of the shown frame with unsaved box and track edits applied. */
export function currentBoxes(s: State = get()): Box[] {
  const f = s.data.frame;
  const edits = s.drafts[f];
  const key = [s.data.boxes, edits, s.trackEdits, f, s.poses];
  if (memo && memo.key.every((k, i) => k === key[i])) return memo.out;
  let out = s.data.boxes;
  const tracks = Object.keys(s.trackEdits).length > 0;
  if (edits || tracks) {
    const list: Box[] = [];
    for (const b of s.data.boxes) {
      const e = edits?.[b.id];
      const box = e ? e.box : b;
      if (box) list.push(box);
    }
    if (edits) for (const e of Object.values(edits)) if (!e.base && e.box) list.push(e.box);
    const T = tracks && s.poses && f >= 0 ? pose(s.poses, f) : null;
    if (T) list.push(...filledBoxes(s, f, T, edits));
    out = tracks ? list.map((b) => overlay(b, b.track_id ? s.trackEdits[b.track_id] : undefined, T)) : list;
  }
  memo = { key, out };
  return out;
}

export const selectedBox = (s: State = get()) => currentBoxes(s).find((b) => b.id === s.selectedId) ?? null;
export const dirtyFrames = (s: State = get()) => Object.keys(s.drafts).map(Number).sort((a, b) => a - b);
export const issuesFor = (s: State, box: Box | null) =>
  box ? s.data.issues.filter((i) => i.annotation_id === box.id || (i.source === "lidar" && i.track_id && i.track_id === box.track_id)) : [];

/** Unsaved box changes, optionally of one track. */
export function pendingEntries(s: State, track?: string | null) {
  const out: { frame: number; id: string; edit: BoxEdit }[] = [];
  for (const [f, edits] of Object.entries(s.drafts)) {
    for (const [id, edit] of Object.entries(edits)) {
      const tid = (edit.box ?? edit.base)?.track_id ?? null;
      if (track === undefined || tid === track) out.push({ frame: Number(f), id, edit });
    }
  }
  return out;
}

export function hasPending(s: State, track?: string | null) {
  if (track === undefined) return Object.keys(s.drafts).length > 0 || Object.keys(s.trackEdits).length > 0;
  return (!!track && !!s.trackEdits[track]) || pendingEntries(s, track).length > 0;
}

/** Number of unsaved changes: edited boxes plus tracks with class / size / motion changes. */
export const pendingCount = (s: State = get()) => pendingEntries(s).length + Object.keys(s.trackEdits).length;

export type EditState = "new" | "edited" | "saved" | "accepted" | null;
/** Where a box stands: unsaved new box / unsaved edit / saved manual box / accepted automatic box. */
export function editState(s: State, box: Box): EditState {
  const e = s.drafts[s.data.frame]?.[box.id];
  if ((e && !e.base) || (!e && box.source_stage === "static_fill" && !s.data.boxes.some((b) => b.id === box.id))) return "new";
  if (e || (box.track_id && s.trackEdits[box.track_id])) return "edited";
  if (box.source_model === "manual" || box.source_stage === "manual") return "saved";
  if (box.tracking?.review_status === "manual_accepted") return "accepted";
  return null;
}

// ------------------------------------------------------------------ helpers
export function toast(text: string, kind: Toast["kind"] = "info", action?: Toast["action"]) {
  const id = ++toastId;
  set((s) => ({ toasts: [...s.toasts.slice(-3), { id, text, kind, action }] }));
  window.setTimeout(() => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })), kind === "error" ? 7000 : 3500);
}

export function setView(patch: Partial<ViewSettings>) {
  const view = { ...get().view, ...patch };
  set({ view });
  try {
    localStorage.setItem("studio.view", JSON.stringify(view));
  } catch {
    /* storage unavailable */
  }
}

/** Bilingual label for an action; the active language goes into ``label``. */
function labelled(key: Key, vars?: Vars) {
  const labels = both(key, vars);
  return { label: labels[get().view.lang], labels };
}

function scheduleRefresh() {
  window.clearTimeout(refreshTimer);
  refreshTimer = window.setTimeout(() => void refreshAggregates(), 400);
}

export async function refreshAggregates() {
  const { sid } = get();
  if (!sid) return;
  const [overview, objects, history] = await Promise.all([api.overview(sid), api.objects(sid), api.history(sid)]);
  set({ overview, objects: objects.tracks, tracks: objects.tracks, cases: objects.missing, history });
  const t = get().selectedTrack;
  if (t) void loadTrack(t);
}

/** Reload the track list (motion, problems) after decisions. */
export async function reloadCases() {
  const { sid } = get();
  if (!sid) return;
  const objects = await api.objects(sid);
  const active = get().activeCase;
  const fresh = active ? objects.missing.find((c) => c.id === active.id) : undefined;
  set({ objects: objects.tracks, tracks: objects.tracks, cases: objects.missing, ...(fresh ? { activeCase: fresh } : {}) });
}

// ------------------------------------------------------------------- modes
let gateToast = 0;
/** Annotations change only in edit mode; elsewhere the change is refused with a hint. */
export function canEdit(quiet = false) {
  if (get().mode === "edit") return true;
  if (!quiet && Date.now() - gateToast > 2500) {
    gateToast = Date.now();
    toast(tr("toast.viewMode"));
  }
  return false;
}

export function setMode(mode: Mode) {
  set({ mode });
}

// ---------------------------------------------------------------- bootstrap
export async function init() {
  try {
    // A window opened next to another one starts from that window's state.
    const shared = await firstSnapshot;
    const project = await api.currentProject().catch(() => null);
    let sid: string | null = project?.project?.dataset?.loaded_sequence_id ?? null;
    if (!sid) sid = (await api.datasets()).sequences[0]?.id ?? null;
    if (!sid) {
      set({ status: "error", error: tr("app.noSequence"), needsProject: true });
      return;
    }
    if (get().sid && get().sid !== sid) resetSequence();
    const [session, timeline] = await Promise.all([api.session(sid), api.timeline(sid)]);
    const poses = session.poses ? await api.poses(sid).catch(() => null) : null;
    const total = session.sequence.total_frames;
    const stored = Number(localStorage.getItem(`studio.frame.${sid}`));
    const peerFrame = get().frame;
    const frame = shared && peerFrame >= 0 && peerFrame < total ? peerFrame : Number.isFinite(stored) && stored >= 0 && stored < total ? stored : 0;
    set({ sid, session, timeline: timeline.frames, poses, frame, status: "ready", needsProject: false, error: undefined });
    await Promise.all([shared && get().overview ? Promise.resolve() : refreshAggregates(), loadFrame(frame)]);
  } catch (e) {
    set({ status: "error", error: (e as Error).message });
  }
}

// Camera frames are only loaded while a camera view is open in this window.
let cameraViews = 0;
const cameraFrames: string[] = [];
const CAMERA_LIMIT = 16;

function cameraRequest(sid: string, i: number): Promise<ImageBitmap | null> {
  if (!cameraViews || get().timeline[i]?.camera?.rgb?.available === false) return Promise.resolve(null);
  const key = `cam:${i}`;
  if (!cache.has(key)) {
    cameraFrames.push(key);
    while (cameraFrames.length > CAMERA_LIMIT) cache.delete(cameraFrames.shift()!);
  }
  return cached(key, () => api.cameraImage(sid, i).catch(() => null));
}

const maskFrames: string[] = [];
const MASK_LIMIT = 80;

/** SAM3 instances with mask outlines; small (~10 KB), so they come with every frame. */
function maskRequest(sid: string, i: number): Promise<Instance[] | null> {
  const s = get();
  if (!cameraViews || !s.view.masks || !s.session?.review) return Promise.resolve(null);
  const key = `inst:${i}`;
  if (!cache.has(key)) {
    maskFrames.push(key);
    while (maskFrames.length > MASK_LIMIT) cache.delete(maskFrames.shift()!);
  }
  return cached(key, () => api.instances(sid, i).then((r) => r.instances).catch(() => null));
}

/** A camera view opened: from now on frames wait for their camera image (and masks) as well. */
export function registerCamera() {
  cameraViews += 1;
  ensureCameraImage();
  return () => {
    cameraViews -= 1;
  };
}

/** Fetch the shown frame's camera image / masks if the frame was loaded before they were wanted. */
export function ensureCameraImage() {
  const s = get();
  const f = s.data.frame;
  if (!s.sid || f < 0 || s.data.loading || !cameraViews) return;
  if (!s.data.image) {
    void cameraRequest(s.sid, f).then((image) => {
      if (image && get().data.frame === f && !get().data.image) set((st) => ({ data: { ...st.data, image } }));
    });
  }
  if (!s.data.instances && s.view.masks) {
    void maskRequest(s.sid, f).then((instances) => {
      if (instances && get().data.frame === f && !get().data.instances) set((st) => ({ data: { ...st.data, instances } }));
    });
  }
}

/** Another sequence: frame caches and everything tied to the old one go. */
function resetSequence() {
  cache.clear();
  lidarKeys.length = 0;
  cameraFrames.length = 0;
  maskFrames.length = 0;
  set({
    drafts: {}, trackEdits: {}, candidate: null, undoStack: [], redoStack: [], editSession: null, doneReady: null, selectedId: null, selectedTrack: null,
    activeCase: null, activeIssue: null, suggestion: null, preview: null, previewOption: null, proposals: {}, trackDetail: null, cases: [], tracks: [], history: [],
    objects: [], overview: null, data: { frame: -1, boxes: [], layer: null, issues: [], calibration: null, points: null, image: null, instances: null, loading: true },
  });
}

/** After the project setup loaded a dataset: start over on it and tell the other windows. */
export async function reloadSequence() {
  set({ status: "loading" });
  await init();
  afterWrite(null);
}

/** Another window may have loaded a different dataset: follow it. */
async function followSequence() {
  const project = await api.currentProject().catch(() => null);
  const sid = project?.project?.dataset?.loaded_sequence_id ?? null;
  if (sid && sid !== get().sid) {
    set({ status: "loading" });
    await init();
  }
}

function frameRequests(sid: string, i: number) {
  return Promise.all([
    cached(`boxes:${i}`, () => api.boxes(sid, i)),
    cached(`issues:${i}`, () => api.issues(sid, i).catch(() => ({ frame_index: i, issues: [] as FrameIssue[] }))),
    cached(`cal:${i}`, () => api.calibration(sid, i).catch(() => null)),
    cached(`lidar:${i}`, () => api.lidar(sid, i).catch(() => null)),
    cameraRequest(sid, i),
    maskRequest(sid, i),
  ]);
}

export function prefetch(from: number, count: number) {
  const { sid, session } = get();
  if (!sid || !session) return;
  for (let k = 1; k <= count; k++) {
    const i = from + k;
    if (i < session.sequence.total_frames) void frameRequests(sid, i).catch(() => undefined);
  }
}

async function loadFrame(i: number) {
  const sid = get().sid;
  if (!sid) return;
  const token = ++loadToken;
  set((s) => ({ data: { ...s.data, loading: true } }));
  try {
    const [boxes, issues, calibration, points, image, instances] = await frameRequests(sid, i);
    if (token !== loadToken) return;
    const data = {
      frame: i, boxes: boxes.boxes, layer: boxes.layer, issues: issues.issues, calibration: calibration as Calibration | null, points: points as Float32Array | null,
      image, instances, loading: false,
    };
    // The open track stays selected from frame to frame (including boxes a static object is filled into).
    const s = get();
    const list = currentBoxes({ ...s, data });
    let selectedId = s.selectedId;
    if (s.selectedTrack) selectedId = list.find((b) => b.track_id === s.selectedTrack)?.id ?? null;
    else if (selectedId && !list.some((b) => b.id === selectedId)) selectedId = null;
    set({ data, selectedId });
    sendReady(i);
  } catch (e) {
    if (token === loadToken) set((s) => ({ data: { ...s.data, frame: i, loading: false, error: (e as Error).message } }));
  }
}

export async function reloadFrame(frames?: number[]) {
  const { frame } = get();
  invalidate(frames ?? [frame]);
  invalidate([frame]);
  await loadFrame(frame);
}

// --------------------------------------------------------------- navigation
export function setFrame(i: number) {
  const s = get();
  if (!s.session) return;
  const n = s.session.sequence.total_frames;
  const next = Math.max(0, Math.min(n - 1, Math.round(i)));
  if (next === s.frame && s.data.frame === next) return;
  frameAskedAt = performance.now();
  set({ frame: next });
  try {
    localStorage.setItem(`studio.frame.${s.sid}`, String(next));
  } catch {
    /* ignore */
  }
  void loadFrame(next);
  if (!s.playing) prefetch(next, 2);
}

export const step = (d: number) => setFrame(get().frame + d);

// Playback runs in the window that started it; the others follow the shared frame. The next
// frame comes only when this window and every other window show the current one (LiDAR and
// camera), so views never drift apart; a window that does not answer is waited for 700 ms.
let playTimer = 0;
let frameAskedAt = 0;
export function togglePlay(force?: boolean) {
  const playing = force ?? !get().playing;
  set({ playing, playOwner: playing ? WINDOW_ID : null });
  runPlayback();
}

function runPlayback() {
  window.clearTimeout(playTimer);
  const s = get();
  if (!s.playing || s.playOwner !== WINDOW_ID || !s.session) return;
  const interval = 1000 / (s.session.sequence.fps * s.speed);
  playTimer = window.setTimeout(() => {
    const st = get();
    if (!st.playing || st.playOwner !== WINDOW_ID || !st.session) return;
    const shownEverywhere = st.data.frame === st.frame && !st.data.loading && (peersShow(st.frame) || performance.now() - frameAskedAt > 700);
    if (shownEverywhere) {
      if (st.frame >= st.session.sequence.total_frames - 1) {
        set({ playing: false, playOwner: null });
        return;
      }
      setFrame(st.frame + 1);
      prefetch(st.frame + 1, 6);
    }
    runPlayback();
  }, s.data.loading || !peersShow(s.frame) ? 15 : interval);
}

// ---------------------------------------------------------------- selection
const sameBox = (a: Box, b: Box) => Object.keys(changedFields(a, b)).length === 0;

/** Leaving an object: an untouched candidate box is dropped, other changes are saved when autosave is on. */
function leaveTrack(tid: string) {
  const s = get();
  const c = s.candidate;
  if (c && c.track === tid) {
    const e = s.drafts[c.frame]?.[c.id];
    if (!e?.box || (sameBox(e.box, c.initial) && !s.trackEdits[tid])) set(withoutEntry(get(), c.frame, c.id));
    set({ candidate: null });
  }
  if (get().mode === "edit" && get().view.autoSave && hasPending(get(), tid)) void saveDrafts({ track: tid });
}

/** Open a track (one object): every view, the track panel and ✓ / ✗ follow it. */
function focusTrack(next: string | null) {
  const prev = get().selectedTrack;
  if (prev === next) return;
  if (prev) leaveTrack(prev);
  set({ selectedTrack: next, trackDetail: null, editSession: next ? { track: next, actions: [] } : null });
  if (next) void loadTrack(next);
}

export function select(id: string | null, opts: { focus?: boolean } = {}) {
  const box = id ? currentBoxes().find((b) => b.id === id) ?? null : null;
  focusTrack(box?.track_id ?? null);
  set({ selectedId: box ? box.id : null, ...(opts.focus ? { focusTick: get().focusTick + 1 } : {}) });
}

/** Open a track at a frame (track list, command palette). */
export async function openTrack(tid: string, frame: number) {
  focusTrack(tid);
  set({ selectedId: null, activeCase: null, activeIssue: null, preview: null, previewOption: null, doneReady: null });
  setFrame(frame);
  await waitForFrame(frame);
  if (get().selectedTrack !== tid || get().data.frame !== frame) return;
  const b = currentBoxes().find((x) => x.track_id === tid);
  set({ selectedId: b?.id ?? null, focusTick: get().focusTick + 1 });
}

export async function loadTrack(trackId: string) {
  const sid = get().sid;
  if (!sid) return;
  try {
    const detail = await api.track(sid, trackId);
    if (get().selectedTrack === trackId) set({ trackDetail: detail });
  } catch {
    if (get().selectedTrack === trackId) set({ trackDetail: null });
  }
}

/** Ask every open view (3D, BEV, camera, three-view) to centre on the selection / preview. */
export function focusSelection() {
  set((s) => ({ focusTick: s.focusTick + 1 }));
}

// -------------------------------------------------------------------- drafts
/** Snapshot the unsaved state so the next change can be undone locally. */
export function beginEdit() {
  if (!canEdit(true)) return;
  const s = get();
  set({ undoStack: [...s.undoStack.slice(-199), { frame: s.data.frame, drafts: s.drafts, trackEdits: s.trackEdits }] });
}

function withoutEntry(s: State, frame: number, id: string) {
  const edits = { ...(s.drafts[frame] ?? {}) };
  delete edits[id];
  const drafts = { ...s.drafts };
  if (Object.keys(edits).length) drafts[frame] = edits;
  else delete drafts[frame];
  return { drafts };
}

const POSE_FIELDS = ["center", "yaw", "pitch", "roll"] as const;

/**
 * Change a box. Class and size belong to the object and go to every frame of its
 * track; position and heading belong to this frame, unless the object is static,
 * in which case its one map pose moves and every frame follows.
 */
export function updateBox(id: string, patch: Partial<Box> | ((b: Box) => Partial<Box>)) {
  if (!canEdit()) return;
  const s = get();
  const f = s.data.frame;
  const cur = currentBoxes(s).find((b) => b.id === id);
  if (!cur || f < 0) return;
  const p = typeof patch === "function" ? patch(cur) : patch;
  const tid = cur.track_id ?? null;
  let te = tid ? s.trackEdits[tid] : undefined;
  const own: Partial<Box> = {};
  for (const [k, v] of Object.entries(p)) {
    if (tid && (k === "class_name" || k === "size")) te = { ...te, [k]: v };
    else (own as Record<string, unknown>)[k] = v;
  }
  let respan = false;
  if (tid && s.poses && cur.motion_state === "static" && POSE_FIELDS.some((k) => k in own)) {
    const prev = te?.motion?.static ? te.motion : null;
    te = { ...te, motion: { ...prev, static: true, size: prev?.size ?? cur.size, class_name: prev?.class_name ?? cur.class_name, ...boxToWorld(pose(s.poses, f), { ...cur, ...own }) } };
    for (const k of POSE_FIELDS) delete own[k];
    respan = true;
  }
  if (tid && "size" in p && te?.motion?.static) respan = true;
  let drafts = s.drafts;
  if (Object.keys(own).length) {
    const prev = s.drafts[f]?.[id];
    const base = prev ? prev.base : s.data.boxes.find((b) => b.id === id) ?? null;
    const raw = prev?.box ?? base;
    if (raw) {
      const box = { ...raw, ...own };
      if (base && sameBox(base, box)) drafts = withoutEntry(s, f, id).drafts;
      else drafts = { ...s.drafts, [f]: { ...(s.drafts[f] ?? {}), [id]: { base, box } } };
    }
  }
  set({ drafts, ...(tid && te && te !== s.trackEdits[tid] ? { trackEdits: { ...s.trackEdits, [tid]: te } } : {}) });
  if (tid && respan) scheduleSpan(tid);
}

// ------------------------------------------------------------- static fill
const spanTimers = new Map<string, number>();
const pinKey = (m: StaticPin, size?: Vec3) => `${m.w.join()}|${m.q.join()}|${size ? `${size.x},${size.y},${size.z}` : ""}`;

function patchPin(tid: string, patch: Partial<StaticPin>) {
  const te = get().trackEdits[tid];
  if (!te?.motion?.static) return;
  set({ trackEdits: { ...get().trackEdits, [tid]: { ...te, motion: { ...te.motion, ...patch } } } });
}

/** Recompute (debounced) the frames a static object is filled into after its pose or size changed. */
function scheduleSpan(tid: string, delay = 450) {
  window.clearTimeout(spanTimers.get(tid));
  patchPin(tid, { spanLoading: true });
  spanTimers.set(tid, window.setTimeout(() => void refreshSpan(tid), delay));
}

async function refreshSpan(tid: string) {
  const s = get();
  const te = s.trackEdits[tid];
  const m = te?.motion;
  const size = te?.size ?? (m?.static ? m.size : undefined);
  if (!s.sid || !m?.static || !size) return;
  const key = pinKey(m, size);
  try {
    const r = await api.staticSpan(s.sid, tid, { w: m.w, q: m.q, size });
    const now = get().trackEdits[tid];
    // A newer pose or size is already waiting for its own answer.
    if (!now?.motion?.static || pinKey(now.motion, now.size ?? now.motion.size) !== key) return;
    patchPin(tid, { fill: r.fill, overlaps: r.overlaps, hidden: r.hidden, spanLoading: false, spanError: undefined });
  } catch (e) {
    patchPin(tid, { spanLoading: false, spanError: (e as Error).message });
  }
}

export function editBox(id: string, patch: Partial<Box> | ((b: Box) => Partial<Box>)) {
  beginEdit();
  updateBox(id, patch);
}

/** Change class / size / motion of a whole track (``patchTrack`` skips the undo snapshot, for scrubbing). */
export function patchTrack(tid: string, patch: Partial<TrackEdit>) {
  if (!canEdit()) return;
  const s = get();
  set({ trackEdits: { ...s.trackEdits, [tid]: { ...s.trackEdits[tid], ...patch } } });
}

export function setTrackEdit(tid: string, patch: Partial<TrackEdit>) {
  beginEdit();
  patchTrack(tid, patch);
  const m = get().trackEdits[tid]?.motion;
  if (m?.static && ("size" in patch || "motion" in patch)) scheduleSpan(tid, "motion" in patch ? 0 : 450);
}

/** Pin a track to the map pose it has in the shown frame (or the nearest frame), or let it move again. */
export function setStatic(tid: string, on: boolean) {
  if (!canEdit()) return;
  const s = get();
  if (!on) return setTrackEdit(tid, { motion: { static: false } });
  if (!s.poses) return toast(tr("toast.noPoses"), "error");
  const box = currentBoxes(s).find((b) => b.track_id === tid);
  let pinned: WorldPose | null = box ? boxToWorld(pose(s.poses, s.data.frame), box) : null;
  if (!pinned && s.trackDetail?.track_id === tid) {
    const rows = s.trackDetail.boxes.filter((r) => r.w && r.q);
    const near = rows.reduce<(typeof rows)[number] | null>((a, r) => (!a || Math.abs(r.frame - s.frame) < Math.abs(a.frame - s.frame) ? r : a), null);
    if (near) pinned = { w: near.w!, q: near.q as WorldPose["q"] };
  }
  if (!pinned) return toast(tr("toast.noPoses"), "error");
  const te = s.trackEdits[tid];
  const rows = s.trackDetail?.track_id === tid ? s.trackDetail.boxes : [];
  const med = (k: 0 | 1 | 2) => [...rows.map((r) => r.s[k])].sort((a, b) => a - b)[Math.floor(rows.length / 2)];
  const size = te?.size ?? box?.size ?? (rows.length ? { x: med(0), y: med(1), z: med(2) } : undefined);
  const class_name = te?.class_name ?? box?.class_name ?? s.trackDetail?.class_name;
  setTrackEdit(tid, { motion: { static: true, ...pinned, size, class_name } });
}

/** One size for the whole track: the median of its boxes. */
export function unifySize(tid: string) {
  const s = get();
  const rows = s.trackDetail?.track_id === tid ? s.trackDetail.boxes : [];
  const box = currentBoxes(s).find((b) => b.track_id === tid);
  if (!rows.length && !box) return;
  const med = (k: 0 | 1 | 2) => [...rows.map((r) => r.s[k])].sort((a, b) => a - b)[Math.floor(rows.length / 2)];
  setTrackEdit(tid, { size: rows.length ? { x: med(0), y: med(1), z: med(2) } : box!.size });
}

export function addBox(box: Box) {
  if (!canEdit()) return;
  beginEdit();
  const s = get();
  const f = s.data.frame;
  set({ drafts: { ...s.drafts, [f]: { ...(s.drafts[f] ?? {}), [box.id]: { base: null, box } } } });
  select(box.id);
}

function removeBox(id: string) {
  const s = get();
  const f = s.data.frame;
  const prev = s.drafts[f]?.[id];
  const filled: Box | undefined = prev ? undefined : currentBoxes(s).find((b) => b.id === id && b.source_stage === "static_fill" && !s.data.boxes.some((x) => x.id === id));
  const filledTrack = filled?.track_id;
  if (filledTrack) {
    const m = s.trackEdits[filledTrack]?.motion;
    if (m?.static) patchPin(filledTrack, { fill: (m.fill ?? []).filter((x) => x !== f) });
    if (get().selectedId === id) set({ selectedId: null });
    return;
  }
  if (prev && !prev.base) set(withoutEntry(s, f, id));
  else {
    const base = prev?.base ?? s.data.boxes.find((b) => b.id === id);
    if (!base) return;
    set({ drafts: { ...s.drafts, [f]: { ...(s.drafts[f] ?? {}), [id]: { base, box: null } } } });
  }
  if (get().selectedId === id) set({ selectedId: null });
}

export function deleteBox(id: string) {
  if (!canEdit()) return;
  beginEdit();
  removeBox(id);
}

export function undoLocal(): boolean {
  const s = get();
  const last = s.undoStack[s.undoStack.length - 1];
  if (!last) return false;
  set({ drafts: last.drafts, trackEdits: last.trackEdits, undoStack: s.undoStack.slice(0, -1) });
  if (last.frame >= 0 && last.frame !== s.frame) setFrame(last.frame);
  return true;
}

export function discardDrafts() {
  beginEdit();
  set({ drafts: {}, trackEdits: {}, candidate: null });
  if (get().selectedId && !currentBoxes().some((b) => b.id === get().selectedId)) set({ selectedId: null });
}

function withoutTrack(s: State, tid: string) {
  let drafts = s.drafts;
  for (const { frame, id } of pendingEntries(s, tid)) drafts = withoutEntry({ ...s, drafts }, frame, id).drafts;
  const trackEdits = { ...s.trackEdits };
  delete trackEdits[tid];
  return { drafts, trackEdits, ...(s.candidate?.track === tid ? { candidate: null } : {}) };
}

const uid = (n = 8) => Math.random().toString(36).slice(2, 2 + n);

// ---------------------------------------------------------------- new boxes
function manualBox(partial: Partial<Box>, fallback: { class_name: string; track_id?: string | null }): Box {
  return {
    ...partial,
    id: partial.id ?? `studio-${uid(10)}`, class_name: partial.class_name ?? fallback.class_name, track_id: partial.track_id ?? fallback.track_id ?? `MAN-${uid(8)}`,
    score: partial.score ?? 1, source_model: "manual", source_stage: "manual", roll: partial.roll ?? 0, pitch: partial.pitch ?? 0, yaw: partial.yaw ?? 0,
  } as Box;
}

// --------------------------------------------------------------------- saving
/** Whether a track exists only as unsaved new boxes (its class / size are written into those boxes). */
function isNewTrack(s: State, tid: string) {
  if (s.tracks.some((t) => t.track_id === tid) || s.trackDetail?.track_id === tid || s.data.boxes.some((b) => b.track_id === tid)) return false;
  return pendingEntries(s, tid).every((e) => !e.edit.base);
}

type Built = {
  changes: { frame_index: number; ops: EditOp[] }[];
  track_ops: Record<string, unknown>[];
  tracks: string[];
  count: number;
  entries: { frame: number; id: string; edit: BoxEdit }[];
  edits: [string, TrackEdit][];
  stats: Map<string, { added: number; deleted: number; posed: number; filled: number }>;
};

function buildRequest(s: State, only?: string): Built {
  const byFrame = new Map<number, EditOp[]>();
  const stats = new Map<string, { added: number; deleted: number; posed: number; filled: number }>();
  const skips = new Map<string, Set<number>>();
  const stat = (tid: string) => stats.get(tid) ?? stats.set(tid, { added: 0, deleted: 0, posed: 0, filled: 0 }).get(tid)!;
  const skip = (tid: string, f: number) => (skips.get(tid) ?? skips.set(tid, new Set()).get(tid)!).add(f);
  const entries = pendingEntries(s, only);
  let count = 0;
  for (const { frame, id, edit } of entries) {
    const tid = (edit.box ?? edit.base)!.track_id ?? null;
    const te = tid ? s.trackEdits[tid] : undefined;
    const ops = byFrame.get(frame) ?? [];
    if (!edit.base && edit.box) {
      const { _rev, ...box } = overlay(edit.box, te, s.poses ? pose(s.poses, frame) : null);
      ops.push({ op: "add", box });
      if (tid) { skip(tid, frame); stat(tid).added++; }
    } else if (!edit.box) {
      ops.push({ op: "delete", id, rev: edit.base!._rev });
      if (tid) { skip(tid, frame); stat(tid).deleted++; }
    } else {
      const fields = changedFields(edit.base!, edit.box);
      if (te?.motion?.static) for (const k of POSE_FIELDS) delete fields[k];
      if (Object.keys(fields).length) {
        ops.push({ op: "update", id, rev: edit.base!._rev, set: fields });
        if (tid) stat(tid).posed++;
      }
    }
    if (ops.length) byFrame.set(frame, ops);
  }
  const track_ops: Record<string, unknown>[] = [];
  const edits = Object.entries(s.trackEdits).filter(([tid]) => only === undefined || tid === only);
  for (const [tid, te] of edits) {
    stat(tid);
    if (isNewTrack(s, tid)) continue;
    const skip_frames = [...(skips.get(tid) ?? [])];
    if (te.class_name) track_ops.push({ op: "set_class", track_id: tid, class_name: te.class_name, skip_frames });
    if (te.size) track_ops.push({ op: "set_size", track_id: tid, size: te.size, skip_frames });
    if (te.motion?.static) {
      const fill_frames = (te.motion.fill ?? []).filter((f) => !skips.get(tid)?.has(f));
      track_ops.push({ op: "set_static", track_id: tid, w: te.motion.w, q: te.motion.q, skip_frames, fill_frames, size: te.size ?? te.motion.size, class_name: te.class_name ?? te.motion.class_name });
      stat(tid).filled = fill_frames.length;
    }
    else if (te.motion) track_ops.push({ op: "set_motion", track_id: tid, motion: "dynamic", skip_frames });
    count += 1;
  }
  const changes = [...byFrame.entries()].sort((a, b) => a[0] - b[0]).map(([frame_index, ops]) => ({ frame_index, ops }));
  count += changes.reduce((n, c) => n + c.ops.length, 0);
  return { changes, track_ops, tracks: [...stats.keys()], count, entries, edits, stats };
}

/** History label of a save: what changed on which object, in both languages. */
function describe(s: State, built: Built, confirm: boolean) {
  const text = (lang: Lang) => {
    if (built.tracks.length !== 1) return translate(lang, "label.edit", { n: built.count, f: built.changes.length });
    const tid = built.tracks[0];
    const te = s.trackEdits[tid];
    const st = built.stats.get(tid)!;
    const parts: string[] = [];
    if (te?.class_name) parts.push(translate(lang, "lbl.class", { cls: className(te.class_name, lang) }));
    if (te?.size) parts.push(translate(lang, "lbl.size", { l: te.size.x.toFixed(2), w: te.size.y.toFixed(2), h: te.size.z.toFixed(2) }));
    if (te?.motion) parts.push(translate(lang, te.motion.static ? "lbl.static" : "lbl.dynamic"));
    if (st.filled) parts.push(translate(lang, "lbl.filled", { n: st.filled }));
    if (st.posed) parts.push(translate(lang, "lbl.pose", { n: st.posed }));
    if (st.added) parts.push(translate(lang, "lbl.added", { n: st.added }));
    if (st.deleted) parts.push(translate(lang, "lbl.deleted", { n: st.deleted }));
    return `${confirm ? "✓ " : ""}${tid}: ${parts.join(" · ") || translate(lang, "lbl.none")}`;
  };
  const labels = { zh: text("zh"), en: text("en") };
  return { label: labels[s.view.lang], labels };
}

/**
 * Save unsaved changes (all, or one track's). ``resolve`` closes the issues of the
 * object's open case in the same undoable action (the ✓ on a box).
 */
export async function saveDrafts(opts: { track?: string; resolve?: { issue_ids: string[]; case_ids: string[] } | null; quiet?: boolean } = {}) {
  const s = get();
  if (!s.sid || !canEdit()) return null;
  const built = buildRequest(s, opts.track);
  // Only what was sent is cleared: edits made while the request runs stay unsaved.
  const clearSent = () => {
    const st = get();
    let next: Pick<State, "drafts" | "trackEdits"> = { drafts: st.drafts, trackEdits: { ...st.trackEdits } };
    for (const { frame, id, edit } of built.entries) {
      if (next.drafts[frame]?.[id] === edit) next = { ...next, drafts: withoutEntry({ ...st, drafts: next.drafts }, frame, id).drafts };
    }
    for (const [tid, te] of built.edits) if (next.trackEdits[tid] === te) delete next.trackEdits[tid];
    set({ ...next, undoStack: [] });
  };
  if (!built.changes.length && !built.track_ops.length) {
    clearSent();
    return null;
  }
  const resolve = opts.resolve && (opts.resolve.issue_ids.length || opts.resolve.case_ids.length) ? opts.resolve : null;
  try {
    const result = await api.edit(s.sid, {
      kind: resolve ? "confirm" : "edit", ...describe(s, built, !!opts.resolve), changes: built.changes, track_ops: built.track_ops,
      ...(resolve ? { issue_ids: resolve.issue_ids, case_ids: resolve.case_ids, decision: "resolved" } : {}),
    });
    clearSent();
    const c = get().candidate;
    if (c && built.tracks.includes(c.track)) set({ candidate: null });
    remember(result.action_id, built.tracks);
    set({ redoStack: [] });
    afterWrite(result.frames);
    if (!opts.quiet) toast(tr("toast.saved", { n: built.count }), "ok", { label: tr("toast.undoBtn"), run: () => void undoAction(result.action_id) });
    await reloadFrame(result.frames);
    scheduleRefresh();
    return result;
  } catch (e) {
    toast(tr("toast.saveFailed", { msg: (e as Error).message }), "error");
    return null;
  }
}

/** Saved actions of the open track, so ✗ can take them back. */
function remember(actionId: string, tracks: (string | null | undefined)[]) {
  const sess = get().editSession;
  if (sess && tracks.includes(sess.track)) set({ editSession: { ...sess, actions: [...sess.actions, actionId] } });
}

function touchedTracks(s: State, request: EditRequest) {
  const ids = new Set((request.changes ?? []).flatMap((c) => c.ops.map((o) => o.id)).filter(Boolean));
  const fromBoxes = currentBoxes(s).filter((b) => ids.has(b.id)).map((b) => b.track_id);
  const fromOps = (request.track_ops ?? []).flatMap((o) => [o.track_id, o.new_track_id]);
  return [...new Set([...fromBoxes, ...fromOps, ...(request.resolve_tracks ?? [])].filter((x): x is string => typeof x === "string"))];
}

/** Apply a server-side request (track operations, multi-frame suggestions, decisions). */
export async function apply(request: EditRequest, quiet = false) {
  const s = get();
  if (!s.sid || !canEdit()) return null;
  const tracks = touchedTracks(s, request);
  // Unsaved changes of the same objects go first so revisions stay valid.
  for (const tid of tracks) if (hasPending(get(), tid)) await saveDrafts({ track: tid, quiet: true });
  set({ busy: true });
  const label = request.labels ? localize(request.labels, s.view.lang) : request.label;
  try {
    const result = await api.edit(s.sid, { ...request, label });
    set({ redoStack: [] });
    remember(result.action_id, tracks);
    afterWrite(result.frames);
    if (!quiet) toast(tr("toast.applied", { label }), "ok", { label: tr("toast.undoBtn"), run: () => void undoAction(result.action_id) });
    await reloadFrame(result.frames);
    scheduleRefresh();
    return result;
  } catch (e) {
    toast(tr("toast.opFailed", { msg: (e as Error).message }), "error");
    return null;
  } finally {
    set({ busy: false });
  }
}

/** Request helper with a bilingual history label. */
export function withLabel(key: Key, vars: Vars | undefined, request: Omit<EditRequest, "label">): EditRequest {
  return { ...request, ...labelled(key, vars) };
}

export async function decide(issueIds: string[], decision: "accepted" | "ignored" | "resolved", labelKey: Key, vars?: Vars, quiet = false, caseIds: string[] = []) {
  return apply(withLabel(labelKey, vars, { kind: decision === "ignored" ? "ignore" : decision === "accepted" ? "accept" : "resolve", decision, issue_ids: issueIds, case_ids: caseIds }), quiet);
}

// ------------------------------------------------------ track detail actions
/** The object behind the open track: its track-list entry, or the camera-seen object its new box answers. */
export function objectOf(s: State, tid = s.selectedTrack) {
  const object = tid ? s.objects.find((x) => x.track_id === tid) ?? null : null;
  const c = s.activeCase;
  const missing = !object && c && c.kind === "missing" && (!tid || s.candidate?.track === tid || s.candidate === null) ? c : null;
  return { object, missing };
}

/** What Save / Revert / Done / Ignore can do for the open object (buttons grey out otherwise). */
export function trackActionState(s: State) {
  const tid = s.selectedTrack;
  const pending = hasPending(s, tid);
  const saved = tid && s.editSession?.track === tid ? s.editSession.actions.length : 0;
  const { object, missing } = objectOf(s, tid);
  const open = object ? object.status === "open" : missing ? missing.status === "pending" : false;
  const edit = s.mode === "edit" && !s.busy;
  return {
    tid, pending, saved, object, missing, open, edit, doneReady: !!tid && s.doneReady === tid,
    canSave: edit && pending, canRevert: edit && (pending || saved > 0), canDecide: edit && open,
  };
}

/** Save the open object's changes (every frame). Done lights up when it still has open problems. */
export async function saveTrack() {
  const s = get();
  const tid = s.selectedTrack;
  if (!tid || !hasPending(s, tid)) return null;
  const r = await saveDrafts({ track: tid });
  if (r && trackActionState(get()).open) set({ doneReady: tid });
  return r;
}

/**
 * Done / Ignore: close an object's problems (unsaved changes are saved first). The open
 * object by default; a track ID or a camera-seen object without a box from the track list.
 */
export async function decideObject(decision: "resolved" | "ignored", target?: string | Case) {
  const s = get();
  const tid = typeof target === "string" ? target : target ? null : s.selectedTrack;
  if (!canEdit()) return null;
  if (tid && hasPending(s, tid) && !(await saveDrafts({ track: tid, quiet: true }))) return null;
  const { object, missing } = target && typeof target !== "string"
    ? { object: null, missing: get().cases.find((c) => c.id === target.id) ?? target } : objectOf(get(), tid);
  const issueIds = object ? object.pending_ids : missing?.pending_ids ?? [];
  const caseIds = object ? object.case_ids : [];
  if (!issueIds.length && !caseIds.length) return null;
  const id = object?.track_id ?? missing?.group_id ?? tid ?? "";
  const r = await decide(issueIds, decision, decision === "ignored" ? "label.ignore" : "label.resolve", { id }, true, caseIds);
  if (r) {
    const st = get();
    set({
      doneReady: null,
      objects: st.objects.map((o) => (o === object ? { ...o, status: "resolved", open: {}, pending_ids: [], case_ids: [], resolved: o.resolved + 1 } : o)),
      ...(missing ? {
        ...(st.activeCase?.id === missing.id ? { activeCase: { ...missing, status: "done" as const, pending: 0 } } : {}),
        cases: st.cases.map((c) => (c.id === missing.id ? { ...c, status: "done" as const, pending: 0 } : c)),
      } : {}),
    });
    toast(tr(decision === "ignored" ? "toast.ignored" : "toast.caseResolved", { id }), "ok", { label: tr("toast.undoBtn"), run: () => void undoAction(r.action_id) });
  }
  return r;
}

/** Delete a whole track (every frame) and close its problems; the track list asks first. */
export async function deleteTrack(tid: string) {
  if (!canEdit()) return null;
  const r = await apply(withLabel("label.deleteTrack", { id: tid }, { kind: "delete_track", track_ops: [{ op: "delete", track_id: tid }], resolve_tracks: [tid] }));
  if (r && get().selectedTrack === tid) select(null);
  return r;
}

/** One map pose for a static object (median position, common heading) and fill it into the frames it is seen in. */
export async function pinTrack(tid: string) {
  const s = get();
  if (!s.sid || !canEdit()) return;
  try {
    const pin = await api.pin(s.sid, tid);
    setTrackEdit(tid, { motion: { static: true, w: pin.w, q: pin.q, size: pin.size, class_name: pin.class_name } });
  } catch (e) {
    toast(tr("toast.opFailed", { msg: (e as Error).message }), "error");
  }
}

/** After the static batch wrote many frames: reload everything here and in the other windows. */
export async function afterStaticPin(result: { action_id: string; frames: number[] }) {
  afterWrite(null);
  await reloadFrame(result.frames);
  await refreshAggregates();
  toast(tr("toast.staticPinned", { n: result.frames.length }), "ok", { label: tr("toast.undoBtn"), run: () => void undoAction(result.action_id) });
}

/** Download every saved box of the scene as one CSV; in edit mode unsaved changes are saved first. */
export async function exportTracklist() {
  const s = get();
  if (!s.sid) return;
  if (hasPending(s)) {
    if (s.mode === "edit") await saveDrafts({ quiet: true });
    else toast(tr("toast.exportUnsaved"));
  }
  const link = document.createElement("a");
  link.href = api.tracklistUrl(s.sid);
  link.download = "";
  link.click();
}

/** Replace the scene's annotations with a tracklist CSV (the server backs up the current ones first). */
export async function importTracklist(file: File) {
  const s = get();
  if (!s.sid || !canEdit() || !window.confirm(tr("ann.importConfirm", { file: file.name }))) return null;
  return api.importTracklist(s.sid, await file.text(), file.name);
}

/** The active layer was replaced by a published tracking result: start over on it (``tell``: and in the other windows). */
export async function afterPublish(tell = true) {
  resetSequence();
  await refreshSession();
  if (tell) afterWrite(null);
  await Promise.all([refreshAggregates(), loadFrame(get().frame)]);
}

/** Layers and camera review of the open sequence (they change when a tracking result is published). */
async function refreshSession() {
  const sid = get().sid;
  if (!sid) return;
  const session = await api.session(sid).catch(() => null);
  if (session && get().sid === sid) set({ session });
}

/** A new object in this frame with its own one-frame track ID (for missed detections). */
export function addNewObject() {
  if (!canEdit()) return;
  const s = get();
  const c = s.activeCase?.kind === "missing" ? s.activeCase : null;
  const box = manualBox({ center: { x: 10, y: 0, z: -1 }, size: { x: 4.4, y: 1.85, z: 1.6 }, yaw: 0 }, { class_name: c?.class_name ?? "car" });
  addBox(box);
  set({ focusTick: get().focusTick + 1 });
}

/** ✗ on the open object: drop its unsaved changes and undo what was saved since it was opened. */
export async function revertTrack() {
  const s = get();
  const tid = s.selectedTrack;
  if (!tid || !s.sid || !canEdit()) return;
  const actions = s.editSession?.track === tid ? s.editSession.actions : [];
  const local = hasPending(s, tid);
  if (!local && !actions.length) {
    toast(tr("toast.nothingRevert"));
    return;
  }
  if (actions.length && !window.confirm(tr("confirm.revert", { id: tid, n: actions.length }))) return;
  if (local) {
    beginEdit();
    set(withoutTrack(get(), tid));
  }
  const frames: number[] = [];
  const undone: string[] = [];
  for (const id of [...actions].reverse()) {
    try {
      const r = await api.undo(s.sid, id);
      frames.push(...r.frames);
      undone.push(id);
    } catch (e) {
      toast(tr("toast.undoFailed", { msg: (e as Error).message }), "error");
      break;
    }
  }
  if (undone.length) {
    const sess = get().editSession;
    set({ redoStack: [...get().redoStack, ...undone], ...(sess ? { editSession: { ...sess, actions: sess.actions.filter((a) => !undone.includes(a)) } } : {}) });
    afterWrite(frames);
    await reloadFrame(frames);
    scheduleRefresh();
    void reloadCases();
  }
  // A dropped new box leaves nothing to show.
  if (!currentBoxes().some((b) => b.id === get().selectedId)) {
    if (get().trackDetail?.track_id === tid) set({ selectedId: null });
    else select(null);
  }
  toast(tr("toast.reverted", { id: tid }), "ok");
}

// ------------------------------------------------------------------ history
export async function undoAction(id?: string) {
  const s = get();
  if (!s.sid || !canEdit()) return;
  if (!id && undoLocal()) {
    toast(tr("toast.localUndo"));
    return;
  }
  const target = id ? s.history.find((h) => h.id === id) : s.history.find((h) => h.source === "studio" && h.status === "done");
  if (!target && !id) {
    toast(tr("toast.nothingUndo"));
    return;
  }
  const targetId = target?.id ?? id!;
  const name = target ? historyLabel(target, s.view.lang) : targetId;
  try {
    if (target?.source === "review") {
      await api.reviewUndo(s.sid, targetId);
      afterWrite(null);
    } else {
      const r = await api.undo(s.sid, targetId);
      afterWrite(r.frames);
    }
    const sess = get().editSession;
    set({ redoStack: [...get().redoStack, targetId], ...(sess ? { editSession: { ...sess, actions: sess.actions.filter((a) => a !== targetId) } } : {}) });
    toast(tr("toast.undone", { label: name }), "ok");
    await reloadFrame(target?.frames);
    scheduleRefresh();
  } catch (e) {
    toast(tr("toast.undoFailed", { msg: (e as Error).message }), "error");
  }
}

export async function redoAction(id?: string) {
  if (!canEdit()) return;
  const s = get();
  const target = id ?? s.redoStack[s.redoStack.length - 1];
  if (!s.sid || !target) {
    toast(tr("toast.nothingRedo"));
    return;
  }
  try {
    const r = await api.redo(s.sid, target);
    afterWrite(r.frames);
    set({ redoStack: get().redoStack.filter((x) => x !== target) });
    toast(tr("toast.redone"), "ok");
    await reloadFrame(r.frames);
    scheduleRefresh();
  } catch (e) {
    toast(tr("toast.redoFailed", { msg: (e as Error).message }), "error");
  }
}

export const historyLabel = (h: HistoryItem, lang: Lang) => (h.labels ? localize(h.labels, lang) : h.label);

// --------------------------------------------------------------------- cases
/** The box a missing-object case starts from: the suggested box of that frame, else the camera candidate. */
function candidateBox(suggestion: Suggestion | null, issue: IssueDetail, c: Case, frame: number): Box | null {
  const options = [...(suggestion?.options ?? [])].sort((a, b) => Number(b.kind === "add") - Number(a.kind === "add"));
  for (const o of options) {
    for (const change of o.request.changes ?? []) {
      if (change.frame_index !== frame) continue;
      const add = change.ops.find((op) => op.op === "add" && op.box);
      if (add?.box) return manualBox({ ...add.box, id: undefined }, { class_name: c.class_name, track_id: c.track_id });
    }
  }
  const cb = issue.candidate_box;
  if (cb?.center && cb.size) return manualBox({ ...cb, id: undefined, track_id: undefined }, { class_name: cb.class_name ?? c.class_name, track_id: c.track_id });
  return null;
}

/**
 * Open a case: every view, the track panel and the three-view jump to its object,
 * shown white and ready to edit. A missing object gets its box created here.
 */
export async function openCase(c: Case, issueId?: string) {
  const s = get();
  if (!s.sid) return;
  const target = issueId ?? c.keyframe.issue_id ?? c.id;
  focusTrack(c.track_id ?? null);
  set({ activeCase: c, activeIssue: null, suggestion: null, suggestionLoading: false, preview: null, previewOption: null, selectedId: null, doneReady: null });
  setFrame(c.keyframe.frame_index);
  const current = () => get().activeCase?.id === c.id;
  try {
    const issue = await api.issue(s.sid, target);
    if (!current()) return;
    const frame = issue.frame_index ?? c.keyframe.frame_index;
    if (frame !== get().frame) setFrame(frame);
    await waitForFrame(frame);
    if (!current() || get().data.frame !== frame) return;
    set({ activeIssue: { ...issue, id: target } });
    const boxes = currentBoxes();
    const box = (issue.annotation_id ? boxes.find((b) => b.id === issue.annotation_id) : undefined) ?? (c.track_id ? boxes.find((b) => b.track_id === c.track_id) : undefined);
    if (box) {
      select(box.id, { focus: true });
      return;
    }
    set({ suggestionLoading: true });
    const suggestion = await api.suggestion(s.sid, target).catch(() => null);
    if (!current()) return;
    set({ suggestion, suggestionLoading: false });
    const initial = candidateBox(suggestion, issue, c, frame);
    if (!initial) {
      focusSelection();
      return;
    }
    // View mode only shows where the object is; edit mode makes it a box to adjust and save.
    if (get().mode !== "edit") {
      set({ preview: initial, focusTick: get().focusTick + 1 });
      return;
    }
    const st = get();
    const f = st.data.frame;
    set({
      drafts: { ...st.drafts, [f]: { ...(st.drafts[f] ?? {}), [initial.id]: { base: null, box: initial } } },
      candidate: { id: initial.id, frame: f, track: initial.track_id!, caseId: c.id, initial },
    });
    select(initial.id, { focus: true });
  } catch (e) {
    set({ suggestionLoading: false });
    toast(tr("toast.caseFailed", { msg: (e as Error).message }), "error");
  }
}

function waitForFrame(frame: number) {
  const started = Date.now();
  return new Promise<void>((resolve) => {
    const check = () => {
      const s = get();
      // Resolve once the frame is shown, or when the user has moved on.
      if ((s.data.frame === frame && !s.data.loading) || s.frame !== frame || Date.now() - started > 15000) resolve();
      else window.setTimeout(check, 30);
    };
    check();
  });
}

/** Open a track from the list: at its main problem if it has one, else where it is in view. */
export function openObject(o: TrackObject) {
  const f = get().frame;
  const frame = o.status === "open" ? o.focus : f >= o.first && f <= o.last ? f : o.first;
  void openTrack(o.track_id, frame);
}

/** Next / previous object with open problems (missed objects first, then by priority). */
export function nextProblem(direction: 1 | -1) {
  const s = get();
  const list: ({ kind: "missing"; c: Case } | { kind: "track"; o: TrackObject })[] = [
    ...s.cases.filter((c) => c.status === "pending").map((c) => ({ kind: "missing" as const, c, p: c.priority })),
    ...s.objects.filter((o) => o.status === "open").map((o) => ({ kind: "track" as const, o, p: o.priority })),
  ].sort((a, b) => b.p - a.p);
  if (!list.length) return;
  const at = list.findIndex((x) => (x.kind === "missing" ? s.activeCase?.id === x.c.id : x.o.track_id === s.selectedTrack));
  const next = list[(((at + direction) % list.length) + list.length) % list.length];
  if (next.kind === "missing") void openCase(next.c);
  else openObject(next.o);
}

export function adoptProposal(box: Box) {
  if (!canEdit()) return;
  const { proposal_model, _rev, id, ...rest } = box;
  addBox({ ...rest, id: `studio-${uid(8)}`, track_id: `MAN-${uid(6)}`, source_model: "manual", source_stage: "manual" } as Box);
  const s = get();
  set({ proposals: { ...s.proposals, [s.frame]: (s.proposals[s.frame] || []).filter((p) => p.id !== id) } });
}

export const getState = get;
export const setState = set;
