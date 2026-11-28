export type Vec3 = { x: number; y: number; z: number };

export interface Box {
  id: string;
  class_name: string;
  score: number;
  center: Vec3;
  size: Vec3;
  yaw: number;
  roll: number;
  pitch: number;
  track_id?: string | null;
  source_model?: string;
  source_stage?: string | null;
  track_locked?: boolean;
  motion_state?: string | null;
  world_center?: Vec3 | null;
  world_rotation_xyzw?: number[] | null;
  tracking?: Record<string, any> | null;
  detection?: Record<string, any> | null;
  proposal_model?: string;
  _rev?: string;
}

export interface Session {
  sequence: { id: string; name: string; class_names: string[]; total_frames: number; fps: number };
  layers: { active: string | null; chain: string[] };
  review: null | {
    run_id: string; input_layer: string; analysis_version: string; complete: boolean; prompts: string[];
    /** Whether the review describes the active layer (it analysed one of the layers now shown). */
    bound: boolean;
    limits: Record<string, number>;
  };
  poses: boolean;
  classes: string[];
}

export interface TimelineFrame {
  frame_index: number;
  timestamp: number;
  lidar_path: string | null;
  camera: Record<string, { available: boolean; timestamp: number | null; delta_ms: number | null }>;
  radar: Record<string, { available: boolean; timestamp: number | null; delta_ms: number | null }>;
}

export interface Overview {
  frames: number;
  boxes: number[];
  manual: number[];
  problem: number[];
  missing: number[];
  supported: number[];
  uncertain: number[];
  decided: number[];
  lidar: number[];
  nav_review: boolean[] | null;
}

export interface Case {
  id: string;
  source: "camera" | "lidar";
  kind: "track" | "missing";
  track_id: string | null;
  group_id?: string | null;
  class_name: string;
  types: Record<string, number>;
  frames: number[];
  first: number;
  last: number;
  issues: number;
  pending: number;
  status: "pending" | "done";
  priority: number;
  keyframe: { issue_id?: string; frame_index: number };
  issue_ids?: string[];
  pending_ids?: string[];
  track_category?: string | null;
  good_views?: number;
  hits?: number;
  rule?: string;
  detail?: string;
  merge_into?: string;
}

export interface FrameIssue {
  id: string;
  source: "camera" | "lidar";
  annotation_id?: string | null;
  track_id?: string | null;
  class_name: string;
  category: "problem" | "supported" | "uncertain";
  issue_types: string[];
  status: string;
  stale?: boolean;
  missing_box?: boolean;
  candidate_box?: Partial<Box> | null;
  group_id?: string | null;
  mask_ratio?: number | null;
  coverage?: number | null;
  camera_score?: number | null;
  camera_class?: string | null;
  distance?: number | null;
  reasons?: string[];
}

export interface EvalResult {
  category: string;
  issue_types: string[];
  reasons: string[];
  good_view?: boolean;
  mask_ratio?: number | null;
  coverage?: number | null;
  camera_score?: number | null;
  camera_class?: string | null;
  visible_points?: number | null;
  points?: number | null;
  distance?: number | null;
}

export interface EditOp {
  op: "update" | "delete" | "add" | "accept";
  id?: string;
  rev?: string;
  set?: Partial<Box>;
  box?: Partial<Box>;
}

export type I18nText = { zh: string; en: string };

export interface EditRequest {
  kind: string;
  label: string;
  labels?: I18nText;
  note?: string;
  decision?: string | null;
  issue_ids?: string[];
  case_ids?: string[];
  resolve_tracks?: string[];
  changes?: { frame_index: number; ops: EditOp[] }[];
  track_ops?: Record<string, unknown>[];
  interpolate?: Record<string, unknown>[];
}

export interface SuggestionOption {
  id: string;
  kind: "geometry" | "class" | "delete" | "add" | "track";
  scope: "frame" | "track";
  label: I18nText | string;
  detail: I18nText | string;
  confidence: "high" | "medium" | "low";
  preview?: Box;
  before?: EvalResult | null;
  after?: EvalResult | null;
  request: EditRequest;
}

export interface Suggestion {
  issue_id: string;
  frame_index: number;
  types: string[];
  before: EvalResult | null;
  camera_class?: string | null;
  options: SuggestionOption[];
}

export interface IssueDetail {
  id: string;
  frame_index: number;
  track_id?: string | null;
  class_name?: string;
  category?: string;
  issue_types?: string[];
  reasons?: string[];
  metrics?: Record<string, any>;
  matched_instance?: Record<string, any> | null;
  candidate_box?: Partial<Box> | null;
  candidate_group_id?: string | null;
  candidate_group_hits?: number;
  nearby_tracks?: { track_id: string; annotation_id: string; distance_m: number }[];
  review_status?: string;
  stale?: boolean;
  annotation_id?: string | null;
  // LiDAR cases
  rule?: string;
  detail?: string;
  frames?: number[];
  status?: string;
}

export interface TrackSummary {
  track_id: string;
  class_name: string;
  classes: Record<string, number>;
  stages: Record<string, number>;
  first: number;
  last: number;
  count: number;
  manual: number;
  accepted: number;
  class_flicker: boolean;
  motion_state: string;
  /** From the map positions (``auto``) or set in the Studio (``manual``). */
  motion: Motion;
  motion_source: "manual" | "auto";
  spread: number;
}

export type Motion = "static" | "moving" | "uncertain";

/** A track in the track list: motion, open problems by type, how to close them. */
export interface TrackObject extends TrackSummary {
  kind: "track";
  open: Record<string, number>;
  resolved: number;
  pending_ids: string[];
  case_ids: string[];
  priority: number;
  focus: number;
  status: "open" | "resolved" | "clean";
}

export interface TrackCheck { id: string; rule: string; frames: number[]; detail?: string | null; merge_into?: string | null; status: string }

export interface TrackRow {
  frame: number;
  id: string;
  track_id: string;
  class_name: string;
  score: number;
  c: [number, number, number];
  s: [number, number, number];
  r: [number, number, number];
  w: [number, number, number] | null;
  q: number[] | null;
  stage: string | null;
  origin: string | null;
  motion: string | null;
  manual: boolean;
  accepted: boolean;
  pts: number | null;
}

export interface TrackDetail extends TrackSummary {
  boxes: TrackRow[];
  issues: { id: string; frame: number; category: string; type: string; status: string }[];
  /** LiDAR consistency checks of this track. */
  checks: TrackCheck[];
  /** False for static objects: the camera does not judge them (occlusion misleads it). */
  camera_checks: boolean;
}

export interface HistoryItem {
  id: string;
  source: "studio" | "review";
  created: string;
  kind: string;
  label: string;
  labels?: I18nText | null;
  status: string;
  frames: number[];
  boxes: number | null;
  issues: number | null;
  decision?: string;
}

export interface Calibration {
  camera_rgb_intrinsics: { width: number; height: number; K: number[][]; P?: number[][] };
  camera_rgb_projection_matrix?: number[][];
  camera_rgb_lidar_to_camera: number[][];
  motion_alignment?: { camera_delta_ns?: number };
  [key: string]: any;
}

export interface Instance {
  id: string;
  class_name: string;
  score: number;
  bbox: [number, number, number, number];
  /** Mask outline(s) in image pixels; drawn by the camera view. */
  polygons?: [number, number][][];
}

export interface ModelProfile {
  id: string;
  name: string;
  framework: string;
  class_names: string[];
  is_available: boolean;
  dataset_id?: string | null;
  training_dataset?: string | null;
  default_score_threshold: number;
  provider?: string;
  task?: string | null;
}

export interface Job {
  id: string;
  status: string;
  progress: number;
  message: string;
  task_name: string;
  model_name: string;
  start_frame: number;
  end_frame: number;
  error?: string | null;
}

export interface PipelineRoute {
  id: string;
  model: string;
  enabled: boolean;
  /** Model class -> annotation class; classes not listed are dropped. */
  classes: Record<string, string>;
  min_score: number;
  track_min_score: number;
}

export interface PipelineSettings {
  detection: { routes: PipelineRoute[] };
  filter: { front_only: boolean; min_range_m: number; max_range_m: number; min_points: number; class_competition: boolean; overlap: "priority" | "score"; overlap_ratio: number };
  tracking: {
    association_m: number; max_gap_frames: number; velocity_window: number; z_gate_m: number; min_frames: number; size_top_k: number; cross_class: boolean;
    keep_edits: boolean;
    static_link: boolean; static_classes: string[]; static_radius_m: number; static_window_frames: number; static_min_frames: number;
    static_spread_m: number; static_speed_mps: number; static_pin: boolean; static_fill: boolean; static_fill_points: number; static_fill_frames: number;
  };
}

export interface PipelineJob {
  kind: "detect" | "track" | "publish" | "import";
  status: "running" | "done" | "failed" | "cancelled";
  done: number;
  total: number;
  started: string;
  finished?: string;
  error: string | null;
  run_id?: string;
  model?: string;
  file?: string;
}

export interface PipelineStatus {
  settings: PipelineSettings;
  detection: null | { run_id: string; frames: number; created?: string; models: Record<string, { frames: number; complete: boolean }> };
  tracking: null | {
    run_id: string; status: string | null; created?: string; detection_run?: string;
    totals?: { tracks: number; boxes: number; candidates: number };
    classes?: Record<string, { tracks: number; boxes: number }>;
    dropped?: Record<string, number>;
    motion?: Record<string, number>;
    static?: { objects: number; boxes: number; linked: number; filled: number; pinned: boolean };
    kept?: { layer: string; tracks: number; boxes: number; deleted: number; covered: number } | null;
  };
  job: PipelineJob | null;
  active_layer: string | null;
  published: { run_id: string; at: string; replaced: string | null; backup: string; source?: "csv"; file?: string }[];
  raw_floor: number;
  labels: string[];
}

export interface PipelinePreview {
  detection_run: string;
  boxes: number;
  classes: Record<string, number>;
  removed: Record<string, number>;
}
