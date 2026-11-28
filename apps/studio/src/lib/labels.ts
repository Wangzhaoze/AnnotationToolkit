// Domain vocabulary in both UI languages. Server codes stay English.
import type { Lang } from "./i18n";

type Pair = [string, string];
const pick = (pair: Pair | undefined, lang: Lang, fallback: string) => (pair ? pair[lang === "zh" ? 0 : 1] : fallback);

export const CLASS_COLORS: Record<string, string> = {
  car: "#4ea8ff", van: "#a78bfa", truck: "#f5d547", bus: "#ff9f43", pedestrian: "#ff6b9a", person: "#ff6b9a",
  bicycle: "#3ddc97", motorcycle: "#ff7ae5", vehicle: "#4ea8ff", cyclist: "#3ddc97",
};
export const classColor = (name?: string | null) => CLASS_COLORS[String(name || "").toLowerCase()] || "#9aa6b8";
export const CLASS_ORDER = ["car", "van", "truck", "bus", "pedestrian", "bicycle", "motorcycle"];

/** One colour per role, identical in every view (3D, BEV, camera, three-view). */
export const ROLE_COLORS = {
  focus: "#ffffff",
  suggestion: "#34d399",
  candidate: "#ff9f1c",
  proposal: "#22d3ee",
  draft: "#ffb020",
  saved: "#b98cff",
};

export const CATEGORY_COLORS: Record<string, string> = {
  problem: "#ff5d5d", missing: "#ff9f1c", supported: "#34d399", uncertain: "#7b8599", manual: "#b98cff", lidar: "#ffd166", decided: "#4ea8ff",
};

const CLASS_NAMES: Record<string, Pair> = {
  car: ["轿车", "Car"], van: ["厢式货车", "Van"], truck: ["卡车", "Truck"], bus: ["公交车", "Bus"], pedestrian: ["行人", "Pedestrian"],
  person: ["行人", "Pedestrian"], bicycle: ["自行车", "Bicycle"], motorcycle: ["摩托车", "Motorcycle"],
};
export const className = (c: string | null | undefined, lang: Lang) => pick(CLASS_NAMES[String(c)], lang, String(c ?? ""));

const ISSUE_NAMES: Record<string, Pair> = {
  camera_supported: ["相机与点云吻合", "Camera agrees"],
  class_mismatch: ["类别与相机不一致", "Class mismatch"],
  cross_family_semantic_conflict: ["语义大类冲突", "Semantic conflict"],
  oversized_box: ["框可能偏大", "Box too large"],
  undersized_box: ["框可能偏小", "Box too small"],
  box_mask_misalignment: ["框与实例错位", "Box off target"],
  ground_like_false_positive: ["地面状误检", "Ground-like FP"],
  missing_3d_candidate: ["疑似漏检", "Possible miss"],
  manual_box_added: ["人工补框，待复检", "Manual box, recheck"],
  unobservable: ["不具备观察条件", "Not observable"],
  inconclusive: ["证据不足", "Inconclusive"],
  short_track: ["过短轨迹", "Short track"],
  unsupported_fill: ["补全框无点支撑", "Fill without points"],
  heading_flip: ["朝向突变", "Heading flip"],
  possible_fragment: ["轨迹断裂", "Fragmented track"],
  class_flicker: ["轨迹类别跳变", "Class flicker"],
  duplicate: ["重复框", "Duplicate box"],
  yaw_jump: ["朝向突变", "Yaw jump"],
  size_jump: ["尺寸突变", "Size jump"],
  position_jump: ["位置突变", "Position jump"],
  weak_support: ["点云支撑弱（疑似误检）", "Weak support (false detection?)"],
};
export const issueName = (code: string, lang: Lang) => pick(ISSUE_NAMES[code], lang, code);

const ISSUE_EXPLAIN: Record<string, Pair> = {
  class_mismatch: ["相机实例与框内LiDAR点高度吻合，但相机给出的类别不同。通常是类别错误，或相邻目标被并入同一框。",
    "A camera instance matches the box's LiDAR returns but reports a different class. Usually a wrong class, or two objects merged into one box."],
  cross_family_semantic_conflict: ["框内点落在另一大类的相机实例上（例如车辆框落在行人上）。可能是误检或类别完全错误。",
    "The box's returns land on a camera instance of another family (e.g. a vehicle box on a person). Likely a false positive or a wrong class."],
  oversized_box: ["框内大量点不属于对应实例，框可能把背景或相邻物体包进来。",
    "Many returns inside the box are outside the instance mask; the box may include background or a neighbour."],
  undersized_box: ["实例的前景深度点有很大一部分落在框外，框可能太小或位置偏移。",
    "A large share of the instance's foreground returns lies outside the box; it is too small or shifted."],
  box_mask_misalignment: ["2D投影与实例重叠，但框内点几乎不在掩膜里：框可能落在了旁边的物体或背景上。",
    "The projection overlaps the instance, but almost no returns fall inside the mask: the box sits on a neighbour or background."],
  ground_like_false_positive: ["框内点几乎处于同一高度且没有相机实例，像是路面/低矮结构的误检。",
    "Returns are almost flat and no camera instance matches; looks like road surface or a low structure."],
  missing_3d_candidate: ["相机高置信度实例背后有真实LiDAR前景点，但没有任何3D框覆盖。可能是漏检，也可能是相邻框错位。",
    "A confident camera instance has real LiDAR foreground returns but no 3D box covers them. A missed object, or a neighbouring box is misplaced."],
  short_track: ["轨迹只出现极少帧，常见于检测闪烁或轨迹碎片。", "The track exists in very few frames; typical of detector flicker or a fragment."],
  unsupported_fill: ["跟踪器生成的插值/外推框内几乎没有LiDAR点，可能是目标已离开或被遮挡后仍被延续。",
    "Tracker-generated fills contain almost no returns; the object may have left or been occluded while the track continued."],
  heading_flip: ["相邻帧朝向变化超过115°，常见于检测器把车头车尾判反；建议把少数朝向的那段帧旋转180°。",
    "Heading changes by more than 115° between adjacent frames, usually front/back confusion. Rotate the minority-orientation frames by 180°."],
  possible_fragment: ["一条轨迹结束后不久，附近同类目标出现新ID，可能是同一物体被拆成两条轨迹。",
    "Shortly after a track ends, a nearby object of the same family starts a new ID; it may be the same object split in two."],
  class_flicker: ["同一轨迹的不同帧携带了不同类别。", "Frames of one track carry different classes."],
  duplicate: ["同一帧里两个轨迹的框几乎重合，同一物体被检测了两次。删除多余的一个，或把它合并到另一个轨迹。",
    "In the same frames two tracks box almost the same place: one object detected twice. Delete the extra one or merge it into the other track."],
  yaw_jump: ["相邻帧朝向突然变化（不是180°翻转），通常是检测器朝向估计不稳定。",
    "The heading changes abruptly between neighbouring frames (not a 180° flip), usually an unstable detector heading."],
  size_jump: ["相邻帧框尺寸突然变化；同一物体的尺寸应保持一致，可用“统一尺寸”。",
    "The box size changes abruptly between neighbouring frames; one object keeps one size: use Unify size."],
  position_jump: ["相邻帧在地图中的位置跳动超出该类物体可能的速度，可能关联到了别的物体或位置错误。",
    "The map position moves further than this kind of object can between neighbouring frames: a wrong association or a misplaced box."],
  weak_support: ["40 m 内的检测框里只有很少 LiDAR 点，可能是误检。",
    "A detected box within 40 m holds very few LiDAR returns: possibly a false detection."],
};

/** Mask colours per camera class (as the review run renders them). */
export const MASK_COLORS: Record<string, string> = {
  car: "60,180,255", person: "255,90,120", pedestrian: "255,90,120", bicycle: "70,230,150", bus: "255,160,40", van: "190,110,255",
  motorcycle: "255,100,220", truck: "240,220,60",
};
export const issueExplain = (code: string, lang: Lang) => (ISSUE_EXPLAIN[code] ? pick(ISSUE_EXPLAIN[code], lang, "") : "");

const REASONS: Record<string, Pair> = {
  outside_good_camera_fov: ["框不完整位于可靠相机视野内", "Box not fully inside the reliable camera view"],
  range_not_reliable: ["距离超出可靠审核范围", "Outside the reliable review range"],
  near_plane_or_behind_camera: ["过近或位于相机后方", "Too close or behind the camera"],
  image_target_too_small: ["图像目标太小", "Target too small in the image"],
  insufficient_visible_lidar_points: ["可见LiDAR点不足", "Too few visible LiDAR returns"],
  likely_occluded_or_depth_sparse: ["可能被遮挡/深度稀疏", "Likely occluded or sparse depth"],
  camera_no_matching_instance: ["相机未检出匹配实例（不能据此判为误检）", "No matching camera instance (not proof of a false positive)"],
  camera_geometry_or_class_evidence_inconclusive: ["几何或类别证据不充分", "Geometry or class evidence inconclusive"],
  strong_same_class_mask_and_lidar_agreement: ["同类实例掩膜与点云强一致", "Strong same-class mask and LiDAR agreement"],
  strong_camera_instance_with_lidar_depth_but_no_3d_box_coverage: ["相机强实例有LiDAR深度但无框覆盖", "Strong camera instance with LiDAR depth but no 3D box"],
  missing_candidate_not_temporally_confirmed: ["漏检候选未在多帧中重复出现", "Missing candidate not repeated over frames"],
  new_manual_box_requires_camera_recheck: ["新增人工框，待相机复检", "New manual box, camera recheck pending"],
};
export const reasonText = (code: string, lang: Lang) => pick(REASONS[code], lang, code);

const STAGES: Record<string, Pair> = {
  measurement: ["检测", "Detected"], detected: ["检测", "Detected"], gap_fill: ["间隙插值", "Gap fill"], backfill: ["回溯补全", "Backfill"],
  forward_fill: ["前向外推", "Forward fill"], predicted: ["预测", "Predicted"], interpolated: ["插值", "Interpolated"], manual: ["人工", "Manual"],
  manual_interpolated: ["人工插值", "Manual interp."],
};
export const stageName = (code: string, lang: Lang) => pick(STAGES[code], lang, code);
export const STAGE_COLORS: Record<string, string> = {
  measurement: "#4ea8ff", detected: "#4ea8ff", gap_fill: "#7dd3fc", backfill: "#64748b", forward_fill: "#94a3b8", predicted: "#94a3b8",
  interpolated: "#7dd3fc", manual: "#b98cff", manual_interpolated: "#c4b5fd", static_fill: "#2dd4bf", manual_static_fill: "#b98cff",
};

const CONFIDENCE: Record<string, Pair> = { high: ["高", "high"], medium: ["中", "medium"], low: ["低", "low"] };
export const confidenceName = (c: string, lang: Lang) => pick(CONFIDENCE[c], lang, c);

/** Pick the active language from a server {zh, en} text, tolerating plain strings. */
export const localize = (text: unknown, lang: Lang): string => {
  if (typeof text === "string") return text;
  if (!text || typeof text !== "object") return "";
  const t = text as Record<string, string>;
  return String(t[lang] ?? t.en ?? "");
};

export const pct = (v?: number | null) => (v == null ? "—" : `${(v * 100).toFixed(0)}%`);
export const fixed = (v?: number | null, d = 2) => (v == null || !Number.isFinite(v) ? "—" : v.toFixed(d));
