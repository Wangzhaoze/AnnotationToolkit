import type {
  Box, Calibration, Case, EditRequest, EvalResult, FrameIssue, HistoryItem, IssueDetail, Instance, ModelProfile, Overview,
  PipelineJob, PipelinePreview, PipelineSettings, PipelineStatus, Session, Suggestion, TimelineFrame, TrackDetail, TrackObject, TrackSummary,
} from "./types";

type EditResult = { action_id: string; frames: number[]; layer: string; decision: string };

export const API = "/api";

export type FsEntry = { name: string; path: string; is_dir: boolean; is_file: boolean };
export type DatasetCatalog = {
  default_dataset_id?: string; default_scene_id?: string;
  datasets: { id: string; name: string; scenes: { id: string; name: string; available: boolean; reason?: string | null }[] }[];
};

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { ...(init.headers as Record<string, string>) };
  if (init.body && !headers["Content-Type"]) headers["Content-Type"] = "application/json";
  const response = await fetch(API + path, { ...init, headers });
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* keep status text */
    }
    throw new ApiError(response.status, message);
  }
  const type = response.headers.get("content-type") || "";
  if (type.includes("application/json")) return response.json() as Promise<T>;
  return response.arrayBuffer() as unknown as Promise<T>;
}

const post = <T>(path: string, body?: unknown) => request<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });

export const api = {
  currentProject: () => request<any>("/projects/current"),
  projectOpen: (root_path: string) => post<unknown>("/projects/open", { root_path }),
  projectCreate: (name: string, root_path: string) => post<unknown>("/projects/create", { name, root_path }),
  catalog: () => request<DatasetCatalog>("/datasets/catalog"),
  loadDataset: (dataset_id: string, scene_id: string) => post<unknown>("/projects/current/dataset/load", { dataset_id, scene_id }),
  fsRoots: () => request<{ entries: FsEntry[] }>("/filesystem/roots"),
  fsEntries: (path: string) => request<{ entries: FsEntry[] }>(`/filesystem/entries?path=${encodeURIComponent(path)}`),
  datasets: () => request<{ sequences: { id: string; name: string }[] }>("/datasets"),
  timeline: (sid: string) => request<{ frames: TimelineFrame[] }>(`/sequences/${sid}/timeline`),
  calibration: (sid: string, i: number) => request<Calibration>(`/sequences/${sid}/frames/${i}/calibration`),
  lidar: (sid: string, i: number, signal?: AbortSignal) =>
    fetch(`${API}/sequences/${sid}/frames/${i}/lidar`, { signal }).then((r) => {
      if (!r.ok) throw new ApiError(r.status, "LiDAR unavailable");
      return r.arrayBuffer();
    }).then((b) => new Float32Array(b)),
  cameraUrl: (sid: string, i: number, name = "rgb") => `${API}/sequences/${sid}/frames/${i}/camera/${name}`,
  /** Camera frame decoded off the main thread, ready to draw. */
  cameraImage: (sid: string, i: number) =>
    fetch(`${API}/sequences/${sid}/frames/${i}/camera/rgb`).then((r) => {
      if (!r.ok) throw new ApiError(r.status, "Camera unavailable");
      return r.blob();
    }).then((b) => createImageBitmap(b)),
  staticSpan: (sid: string, track: string, body: { w: number[]; q: number[]; size: { x: number; y: number; z: number } }) =>
    post<{ fill: number[]; overlaps: Record<string, number[]>; hidden: number; existing: number; max_range: number; min_points: number }>(
      `/studio/${sid}/tracks/${encodeURIComponent(track)}/static-span`, body),
  radarUrl: (sid: string, i: number, name = "heatmap") => `${API}/sequences/${sid}/frames/${i}/radar/${name}/preview`,
  evidenceUrl: (sid: string, issue: string, crop = true, overlay = true) =>
    `${API}/sequences/${sid}/camera-review/issues/${issue}/evidence?crop=${crop}&overlay=${overlay}`,

  session: (sid: string) => request<Session>(`/studio/${sid}/session`),
  overview: (sid: string) => request<Overview>(`/studio/${sid}/overview`),
  poses: (sid: string) => request<ArrayBuffer>(`/studio/${sid}/poses`).then((b) => new Float32Array(b)),
  cases: (sid: string, status = "pending", source = "all") => request<{ total: number; items: Case[] }>(`/studio/${sid}/cases?status=${status}&source=${source}`),
  boxes: (sid: string, i: number) => request<{ frame_index: number; layer: string | null; boxes: Box[] }>(`/studio/${sid}/frames/${i}/boxes`),
  issues: (sid: string, i: number) => request<{ frame_index: number; issues: FrameIssue[] }>(`/studio/${sid}/frames/${i}/issues`),
  instances: (sid: string, i: number) => request<{ instances: Instance[]; image_size: [number, number] }>(`/studio/${sid}/frames/${i}/instances`),
  evaluate: (sid: string, i: number, box: Partial<Box>) => post<EvalResult>(`/studio/${sid}/frames/${i}/evaluate`, { box }),
  detect: (sid: string, i: number, model: string, threshold: number) =>
    post<{ boxes: Box[] }>(`/studio/${sid}/frames/${i}/detect`, { model_profile_id: model, score_threshold: threshold }),
  tracks: (sid: string) => request<TrackSummary[]>(`/studio/${sid}/tracks`),
  objects: (sid: string) => request<{ tracks: TrackObject[]; missing: Case[] }>(`/studio/${sid}/objects`),
  pin: (sid: string, track: string) =>
    request<{ w: [number, number, number]; q: [number, number, number, number]; size: { x: number; y: number; z: number }; class_name: string }>(`/studio/${sid}/tracks/${encodeURIComponent(track)}/pin`),
  staticPlan: (sid: string) =>
    post<{ tracks: number; boxes: number; filled: number; overlaps: number; per_track: { track_id: string; fill: number[]; overlaps: Record<string, number[]>; existing: number }[] }>(`/studio/${sid}/static/plan`),
  staticApply: (sid: string) => post<EditResult>(`/studio/${sid}/static/apply`),
  track: (sid: string, id: string) => request<TrackDetail>(`/studio/${sid}/tracks/${encodeURIComponent(id)}`),
  issue: (sid: string, id: string) => request<IssueDetail>(`/studio/${sid}/issues/${encodeURIComponent(id)}`),
  suggestion: (sid: string, id: string) => request<Suggestion>(`/studio/${sid}/issues/${encodeURIComponent(id)}/suggestion`),
  edit: (sid: string, body: EditRequest) => post<EditResult>(`/studio/${sid}/edits`, body),
  history: (sid: string) => request<HistoryItem[]>(`/studio/${sid}/history`),
  undo: (sid: string, id: string) => post<{ frames: number[] }>(`/studio/${sid}/history/${id}/undo`),
  redo: (sid: string, id: string) => post<{ frames: number[] }>(`/studio/${sid}/history/${id}/redo`),
  reviewUndo: (sid: string, id: string) => post<unknown>(`/sequences/${sid}/camera-review/actions/${id}/undo`, { confirmed: true }),
  models: (sid: string) => request<{ default_model_profile_id: string; profiles: ModelProfile[] }>(`/jobs/auto-label/models?sequence_id=${sid}`),
  /** One CSV with every saved box of the scene (download). */
  tracklistUrl: (sid: string) => `${API}/studio/${sid}/tracklist.csv`,
  importTracklist: (sid: string, csv: string, name: string) =>
    request<PipelineJob>(`/studio/${sid}/tracklist?name=${encodeURIComponent(name)}`, { method: "POST", body: csv, headers: { "Content-Type": "text/csv" } }),
  pipeline: (sid: string) => request<PipelineStatus>(`/studio/${sid}/pipeline`),
  pipelineSettings: (sid: string, settings: PipelineSettings) =>
    request<PipelineSettings>(`/studio/${sid}/pipeline/settings`, { method: "PUT", body: JSON.stringify({ settings }) }),
  pipelineDetect: (sid: string, settings: PipelineSettings, fresh: boolean) => post<PipelineJob>(`/studio/${sid}/pipeline/detect`, { settings, fresh }),
  pipelinePreview: (sid: string, settings: PipelineSettings) => post<PipelinePreview>(`/studio/${sid}/pipeline/preview`, { settings }),
  pipelineTrack: (sid: string, settings: PipelineSettings) => post<PipelineJob>(`/studio/${sid}/pipeline/track`, { settings }),
  pipelinePublish: (sid: string) => post<PipelineJob>(`/studio/${sid}/pipeline/publish`),
  pipelineCancel: (sid: string) => post<PipelineStatus>(`/studio/${sid}/pipeline/cancel`),
};
