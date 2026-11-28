"""Detection -> filter -> tracking -> publish, as separate steps with editable settings.

Detection keeps every box a model reports (score >= RAW_FLOOR) with the number of LiDAR
returns inside it, so the filter and tracking steps can be re-run with other settings
without inference. Tracking only links boxes into track IDs and gives every track one
size: it never moves, turns, adds, fills or interpolates a box.

Layout (project = the annotation root's parent):
  detection_runs/<scene>/<det-run>/raw/<model>/<frame>.json.gz   every box of every frame
  detection_runs/<scene>/<det-run>/raw/<model>.npz                 the same, as arrays
  annotations/<seq>/tracking_runs/<trk-run>/                       staged, then published layer
  annotations/<seq>/pipeline/state.json                            settings and latest runs
"""
from __future__ import annotations

import copy
import gzip
import json
import math
import shutil
import threading
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from app.services.camera_review import save
from app.services.studio_geometry import FAMILY, to_world, vec
from app.services.studio_index import MOTION_SPREAD
from app.services.studio_tracklist import parse_csv, to_csv

RAW_FLOOR = 0.1
BATCH = 4
# The inference worker's memory grows with every frame until Docker restarts it (out of memory);
# a batch interrupted that way is retried once the worker answers again.
WORKER_RETRIES = 8
WORKER_WAIT_S = 300
LABELS = ('car', 'van', 'truck', 'bus', 'pedestrian', 'bicycle', 'motorcycle')
# Fastest plausible motion per family (m/s); bounds the velocity used to predict a track.
MAX_SPEED = {'vehicle': 30.0, 'cycle': 12.0, 'person': 4.0}
DEFAULT_SETTINGS = dict(
    detection=dict(routes=[
        dict(id='kitti', model='openpcdet_radelft_pv_rcnn_kitti', enabled=True, min_score=0.5, track_min_score=0.6,
             classes={'Car': 'car', 'Pedestrian': 'pedestrian', 'Cyclist': 'bicycle'}),
        dict(id='nuscenes', model='openpcdet_radelft_voxelnext_nuscenes_radelft32', enabled=True, min_score=0.3, track_min_score=0.5,
             classes={'truck': 'van', 'bus': 'bus', 'motorcycle': 'motorcycle'}),
    ]),
    filter=dict(min_range_m=2.5, max_range_m=60.0, min_points=5, class_competition=True, overlap='priority', overlap_ratio=0.5),
    tracking=dict(association_m=2.0, max_gap_frames=10, min_frames=3, size_top_k=5, cross_class=True),
)
LIMITS = dict(min_range_m=(0, 20), max_range_m=(5, 150), min_points=(0, 200), overlap_ratio=(0.05, 1.0),
              association_m=(0.2, 10), max_gap_frames=(0, 50), min_frames=(1, 100), size_top_k=(1, 50))


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stamp() -> str:
    return datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')


def load(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def family(label: str) -> str:
    return FAMILY.get(label, label)


# ------------------------------------------------------------------ geometry
def _corners(x, y, l, w, yaw) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.array([[l, w], [-l, w], [-l, -w], [l, -w]]) / 2
    return local @ np.array([[c, s], [-s, c]]) + (x, y)


def _area(poly: np.ndarray) -> float:
    return abs(float(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], 1)))) / 2


def bev_overlap(a, b) -> float:
    """Bird's-eye intersection of two boxes (x, y, l, w, yaw) over the smaller box's area."""
    if math.hypot(a[0] - b[0], a[1] - b[1]) > (math.hypot(a[2], a[3]) + math.hypot(b[2], b[3])) / 2:
        return 0.0
    poly = _corners(*a); clip = _corners(*b)
    cross = lambda u, v: u[0] * v[1] - u[1] * v[0]
    for c, d in zip(clip, np.roll(clip, -1, axis=0)):
        out = []
        for p, q in zip(poly, np.roll(poly, -1, axis=0)):
            pin = cross(d - c, p - c) >= -1e-9; qin = cross(d - c, q - c) >= -1e-9
            if pin:
                out.append(p)
            if pin != qin:
                den = cross(q - p, d - c)
                if abs(den) > 1e-12:
                    out.append(p + (q - p) * cross(c - p, d - c) / den)
        if len(out) < 3:
            return 0.0
        poly = np.asarray(out)
    return _area(poly) / max(min(a[2] * a[3], b[2] * b[3]), 1e-9)


def count_points(points: np.ndarray, boxes: list[dict]) -> list[int]:
    """LiDAR returns inside each box (x, y, z, l, w, h, yaw)."""
    if not len(boxes) or not len(points):
        return [0] * len(boxes)
    tree = cKDTree(points[:, :3]); out = []
    for b in boxes:
        c = np.array([b['center'][k] for k in 'xyz']); d = np.array([b['size'][k] for k in 'xyz'])
        ids = tree.query_ball_point(c, float(np.linalg.norm(d) / 2))
        if not ids:
            out.append(0); continue
        cos, sin = math.cos(b['yaw']), math.sin(b['yaw'])
        local = (points[ids, :3] - c) @ np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
        out.append(int(np.all(np.abs(local) <= d / 2, axis=1).sum()))
    return out


# -------------------------------------------------------------------- filter
def filter_frame(routes: list[tuple[dict, dict]], cfg: dict, stats: Counter) -> list[dict]:
    """Boxes of one frame that pass the filter.

    ``routes`` pairs each route's settings with its raw rows (arrays of one frame: names,
    score, box (N x 7), points). Within a route the classes compete first (an unused class,
    e.g. nuScenes 'car', can win over 'truck'), then the score, range and point filters
    apply, then overlapping boxes of different routes are resolved by route order or score.
    """
    kept = []
    for priority, (route, rows) in enumerate(routes):
        names, scores, boxes, points = rows['names'], rows['score'], rows['box'], rows['points']
        order = [k for k in np.argsort(-scores) if scores[k] >= route['min_score']]
        stats['below_score'] += int((np.isin(names, list(route['classes'])) & (scores < route['min_score'])).sum())
        winners = []
        for k in order:
            if cfg['class_competition'] and any(bev_overlap(_bev(boxes[k]), _bev(boxes[j])) >= cfg['overlap_ratio'] for j in winners):
                if names[k] in route['classes']:
                    stats['class_competition'] += 1
                continue
            winners.append(k)
        for k in winners:
            label = route['classes'].get(names[k])
            if not label:
                continue
            rng = math.hypot(boxes[k][0], boxes[k][1])
            if rng < cfg['min_range_m'] or rng > cfg['max_range_m']:
                stats['out_of_range'] += 1; continue
            if points[k] < cfg['min_points']:
                stats['few_points'] += 1; continue
            kept.append(dict(route=route['id'], model=route['model'], priority=priority, k=int(k), native=names[k], label=label,
                             score=float(scores[k]), box=[float(v) for v in boxes[k]], points=int(points[k]),
                             track_min_score=route['track_min_score']))
    key = (lambda c: (-c['priority'], -c['score'])) if cfg['overlap'] == 'priority' else (lambda c: -c['score'])
    final = []
    for cand in sorted(kept, key=key):
        if any(bev_overlap(_bev(cand['box']), _bev(other['box'])) >= cfg['overlap_ratio'] for other in final):
            stats['overlap'] += 1; continue
        final.append(cand)
    for cand in final:
        stats['kept:' + cand['label']] += 1
    return sorted(final, key=lambda c: (c['route'], c['k']))


def _bev(box) -> tuple:
    return box[0], box[1], box[3], box[4], box[6]


# ------------------------------------------------------------------ tracking
def link_tracks(frames: list[list[dict]], times: np.ndarray, poses: np.ndarray, cfg: dict) -> list[list[tuple[int, int]]]:
    """Track IDs by frame-to-frame assignment in the map frame.

    A track's next position is predicted from its last two observations (only to gate the
    assignment); boxes are never changed. Returns each track as [(frame, candidate index)].
    """
    group = (lambda c: family(c['label'])) if cfg['cross_class'] else (lambda c: c['label'])
    tracks: list[dict] = []
    for i, cands in enumerate(frames):
        T = poses[i]
        for c in cands:
            c['w'] = T[:3, :3] @ np.asarray(c['box'][:3]) + T[:3, 3]
        active = [t for t in tracks if i - t['obs'][-1][0] <= cfg['max_gap_frames'] + 1]
        cost = np.full((len(active), len(cands)), 1e6)
        for a, t in enumerate(active):
            pred = _predict(t, frames, times, i)
            for b, c in enumerate(cands):
                if group(c) != t['group']:
                    continue
                d = float(np.linalg.norm((c['w'] - pred)[:2]))
                if d <= cfg['association_m'] and abs(c['w'][2] - pred[2]) <= 1.5:
                    cost[a, b] = d
        matched = set()
        if cost.size:
            for a, b in zip(*linear_sum_assignment(cost)):
                if cost[a, b] < 1e5:
                    active[a]['obs'].append((i, int(b))); matched.add(int(b))
        for b, c in enumerate(cands):
            if b not in matched:
                tracks.append(dict(group=group(c), fam=family(c['label']), obs=[(i, b)]))
    return [t['obs'] for t in tracks]


def _predict(track: dict, frames, times, i) -> np.ndarray:
    obs = track['obs']; fi, bi = obs[-1]; last = frames[fi][bi]['w']
    if len(obs) < 2:
        return last
    fj, bj = obs[max(0, len(obs) - 5)]
    dt = times[fi] - times[fj]
    if dt <= 0:
        return last
    v = (last - frames[fj][bj]['w']) / dt
    speed = float(np.linalg.norm(v[:2])); limit = MAX_SPEED.get(track['fam'], 12.0)
    if speed > limit:
        v = v * limit / speed
    return last + v * (times[i] - times[fi])


def summarize_track(cands: list[dict], cfg: dict) -> dict | None:
    """Class, fixed size and motion of one track, or None when it is not confirmed."""
    if len(cands) < cfg['min_frames']:
        return None
    if not any(c['score'] >= c['track_min_score'] for c in cands):
        return dict(rejected='low_peak_score')
    votes = Counter(c['label'] for c in cands); score = Counter()
    for c in cands:
        score[c['label']] += c['score']
    label = max(votes, key=lambda k: (votes[k], score[k]))
    sized = sorted((c for c in cands if c['label'] == label), key=lambda c: -c['score'])[:cfg['size_top_k']]
    size = np.median(np.array([c['box'][3:6] for c in sized]), axis=0)
    xy = np.array([c['w'][:2] for c in cands])
    spread = float(np.percentile(np.linalg.norm(xy - np.median(xy, axis=0), axis=1), 90)) if len(xy) >= 3 else 0.0
    low, high = MOTION_SPREAD['vehicle' if family(label) == 'vehicle' else 'other']
    motion = 'static' if spread <= low else 'dynamic' if spread >= high else 'uncertain'
    return dict(label=label, size=size, motion=motion, spread=spread, peak=max(c['score'] for c in cands))


# ------------------------------------------------------------------- service
class PipelineService:
    def __init__(self, studio):
        self.studio = studio; self.store = studio.store; self.registry = studio.registry
        self.lock = threading.RLock(); self.jobs: dict[str, dict] = {}; self._raw: dict[str, dict] = {}
        self.on_publish = None  # (sid, run) -> None, set by the router to notify the Studio windows

    # paths and state
    def _seq(self, sid) -> Path:
        return self.store._sequence_root(sid)

    def _project(self) -> Path:
        return self.store.root.parent

    def _scene(self, sid) -> str:
        return self.registry.get_summary(sid).name

    def _det_dir(self, sid, run: str) -> Path:
        if Path(run).name != run:
            raise ValueError('Invalid detection run')
        return self._project() / 'detection_runs' / self._scene(sid) / run

    def _layer_dir(self, sid, run: str) -> Path:
        if Path(run).name != run:
            raise ValueError('Invalid tracking run')
        return self._seq(sid) / 'tracking_runs' / run

    def _state(self, sid) -> dict:
        path = self._seq(sid) / 'pipeline' / 'state.json'
        return load(path) if path.is_file() else {}

    def _save_state(self, sid, state: dict) -> None:
        save(self._seq(sid) / 'pipeline' / 'state.json', state)

    def settings(self, sid, patch: dict | None = None) -> dict:
        """Stored settings (defaults where unset), with ``patch`` applied on top."""
        merged = copy.deepcopy(DEFAULT_SETTINGS)
        for layer in (self._state(sid).get('settings') or {}, patch or {}):
            for part in ('filter', 'tracking'):
                merged[part].update(layer.get(part) or {})
            if (layer.get('detection') or {}).get('routes') is not None:
                merged['detection']['routes'] = layer['detection']['routes']
        return self.validate(merged)

    @staticmethod
    def validate(settings: dict) -> dict:
        out = copy.deepcopy(DEFAULT_SETTINGS)
        routes, ids = [], set()
        for r in (settings.get('detection') or {}).get('routes') or []:
            rid = str(r.get('id') or f'route{len(routes) + 1}')[:32]
            if rid in ids or not r.get('model'):
                raise ValueError(f'Invalid detection route {rid}')
            classes = {str(k): str(v) for k, v in (r.get('classes') or {}).items() if v}
            if any(v not in LABELS for v in classes.values()):
                raise ValueError(f'Unknown class in route {rid}')
            ids.add(rid)
            routes.append(dict(id=rid, model=str(r['model']), enabled=bool(r.get('enabled', True)), classes=classes,
                               min_score=float(np.clip(r.get('min_score', 0.5), RAW_FLOOR, 1)),
                               track_min_score=float(np.clip(r.get('track_min_score', r.get('min_score', 0.5)), RAW_FLOOR, 1))))
        out['detection']['routes'] = routes
        for part in ('filter', 'tracking'):
            for key, value in (settings.get(part) or {}).items():
                if key not in out[part]:
                    continue
                if key in LIMITS:
                    lo, hi = LIMITS[key]; value = type(out[part][key])(np.clip(float(value), lo, hi))
                elif key == 'overlap':
                    value = 'score' if value == 'score' else 'priority'
                else:
                    value = bool(value)
                out[part][key] = value
        return out

    def save_settings(self, sid, settings: dict) -> dict:
        with self.lock:
            settings = self.settings(sid, settings); state = self._state(sid); state['settings'] = settings; self._save_state(sid, state)
            return settings

    def status(self, sid) -> dict:
        state = self._state(sid); settings = self.settings(sid)
        detection = None
        if state.get('detection'):
            root = self._det_dir(sid, state['detection'])
            total = self.registry.get_summary(sid).total_frames
            models = {}
            for d in sorted((root / 'raw').glob('*')) if (root / 'raw').is_dir() else []:
                if d.is_dir():
                    models[d.name] = dict(frames=total if (root / 'raw' / f'{d.name}.npz').is_file() else sum(1 for _ in d.glob('*.json.gz')),
                                          complete=(root / 'raw' / f'{d.name}.npz').is_file())
            detection = dict(run_id=state['detection'], models=models, frames=total, created=(load(root / 'config.json') if (root / 'config.json').is_file() else {}).get('created'))
        tracking = None
        if state.get('tracking'):
            report = self._layer_dir(sid, state['tracking']) / 'report.json'
            run = self._layer_dir(sid, state['tracking']) / 'run.json'
            if report.is_file():
                r = load(report)
                tracking = dict(run_id=state['tracking'], status=load(run).get('status') if run.is_file() else None, created=r.get('created'),
                                detection_run=r.get('detection_run'), totals=r.get('totals'), classes=r.get('classes'), dropped=r.get('dropped'),
                                motion=r.get('motion'), settings=r.get('settings'))
        with self.lock:
            job = self.jobs.get(sid)
            job = {k: v for k, v in job.items() if k != 'cancel'} if job else None
        return dict(settings=settings, detection=detection, tracking=tracking, job=job, active_layer=self.store._active_layer(sid),
                    published=state.get('published') or [], raw_floor=RAW_FLOOR, labels=list(LABELS))

    # jobs
    def _start(self, sid, kind: str, target, total: int, **info) -> dict:
        with self.lock:
            job = self.jobs.get(sid)
            if job and job['status'] == 'running':
                raise ValueError('Another pipeline step is still running')
            job = dict(kind=kind, status='running', done=0, total=total, started=now(), message='', error=None, cancel=False, **info)
            self.jobs[sid] = job
        def run():
            try:
                result = target(job)
                job.update(status='cancelled' if job['cancel'] else 'done', result=result)
            except Exception as exc:  # reported to the panel
                job.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            job['finished'] = now()
        threading.Thread(target=run, daemon=True, name=f'pipeline-{kind}').start()
        return {k: v for k, v in job.items() if k != 'cancel'}

    def cancel(self, sid) -> dict:
        with self.lock:
            job = self.jobs.get(sid)
            if job and job['status'] == 'running':
                job['cancel'] = True
        return self.status(sid)

    # ---------------------------------------------------------- detection
    def start_detection(self, sid, settings: dict, fresh: bool = False) -> dict:
        settings = self.save_settings(sid, settings)
        models = list(dict.fromkeys(r['model'] for r in settings['detection']['routes'] if r['enabled']))
        if not models:
            raise ValueError('No detection model is enabled')
        with self.lock:
            state = self._state(sid); run = state.get('detection')
            if fresh or not run or not self._det_dir(sid, run).is_dir():
                run = f'det-{stamp()}'
                save(self._det_dir(sid, run) / 'config.json', dict(run_id=run, sequence_id=sid, raw_floor=RAW_FLOOR, created=now()))
                state['detection'] = run; self._save_state(sid, state)
        total = self.registry.get_summary(sid).total_frames
        return self._start(sid, 'detect', lambda job: self._detect(sid, run, models, job), total * len(models), run_id=run, models=models)

    def _detect(self, sid, run: str, models: list[str], job: dict) -> dict:
        import httpx
        adapter = self.registry.get(sid).adapter; total = self.registry.get_summary(sid).total_frames
        root = self._det_dir(sid, run) / 'raw'; counts = {}
        with httpx.Client(base_url=self.studio.worker_url, timeout=httpx.Timeout(900.0, connect=10.0)) as client:
            for model in models:
                out = root / model; out.mkdir(parents=True, exist_ok=True); job['model'] = model
                if (root / f'{model}.npz').is_file():
                    job['done'] += total; continue
                todo = [i for i in range(total) if not (out / f'{i:06d}.json.gz').is_file()]
                job['done'] += total - len(todo)
                for start in range(0, len(todo), BATCH):
                    if job['cancel']:
                        return dict(run_id=run)
                    chunk = todo[start:start + BATCH]
                    paths = {i: adapter.get_inference_pointcloud_path(i) for i in chunk}
                    body = dict(model_profile_id=model, model_name=model, class_names=[],
                                items=[dict(frame_index=i, pointcloud_path=paths[i], organized_pointcloud_path=adapter.get_frame_summary(i).get('lidar_path')) for i in chunk])
                    response = self._infer(client, body, job)
                    if response is None:
                        return dict(run_id=run)
                    if response.status_code >= 400:
                        raise RuntimeError(f'{model}: {response.text[:400]}')
                    for result in response.json()['results']:
                        i = int(result['frame_index'])
                        boxes = [b for b in result['annotations'] if b['score'] >= RAW_FLOOR]
                        points = np.load(paths[i], allow_pickle=False)
                        for b, n in zip(boxes, count_points(points[np.isfinite(points[:, :3]).all(axis=1)], boxes)):
                            b['points'] = n
                        (out / f'{i:06d}.json.gz').write_bytes(gzip.compress(json.dumps(dict(frame_index=i, model=model, annotations=boxes)).encode(), 3))
                        job['done'] += 1; job['frame'] = i
                counts[model] = self._consolidate(root, model, total)
        return dict(run_id=run, boxes=counts)

    @staticmethod
    def _infer(client, body: dict, job: dict):
        """POST to the worker; after a crash or restart wait until it is back and retry the batch."""
        import httpx
        error = ''
        for _ in range(WORKER_RETRIES):
            try:
                response = client.post('/infer/openpcdet', json=body)
                if response.status_code < 500:
                    return response
                error = response.text[:400]
            except httpx.TransportError as exc:
                error = f'{type(exc).__name__}: {exc}'
            job['retries'] = job.get('retries', 0) + 1
            deadline = time.monotonic() + WORKER_WAIT_S
            while time.monotonic() < deadline:
                if job['cancel']:
                    return None
                try:
                    if client.get('/health', timeout=5).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(3)
        raise RuntimeError(f'Worker failed {WORKER_RETRIES} times: {error}')

    @staticmethod
    def _consolidate(root: Path, model: str, total: int) -> int:
        names, frame, score, box, points = [], [], [], [], []
        for i in range(total):
            for b in json.loads(gzip.decompress((root / model / f'{i:06d}.json.gz').read_bytes()))['annotations']:
                frame.append(i); names.append(b['class_name']); score.append(b['score']); points.append(b.get('points', 0))
                box.append([b['center']['x'], b['center']['y'], b['center']['z'], b['size']['x'], b['size']['y'], b['size']['z'], b['yaw']])
        vocab = sorted(set(names)); index = {n: k for k, n in enumerate(vocab)}
        temp = root / f'{model}.tmp.npz'
        np.savez_compressed(temp, frame=np.asarray(frame, dtype=np.int32), cls=np.asarray([index[n] for n in names], dtype=np.int16),
                            names=np.asarray(vocab), score=np.asarray(score, dtype=np.float32), box=np.asarray(box, dtype=np.float32).reshape(-1, 7),
                            points=np.asarray(points, dtype=np.int32))
        temp.replace(root / f'{model}.npz')
        return len(frame)

    def _raw_arrays(self, sid, run: str, model: str) -> dict:
        path = self._det_dir(sid, run) / 'raw' / f'{model}.npz'
        if not path.is_file():
            raise ValueError(f'Run detection for {model} first')
        key = f'{path}:{path.stat().st_mtime_ns}'
        with self.lock:
            if key not in self._raw:
                data = np.load(path, allow_pickle=False); frame = data['frame']
                self._raw = {k: v for k, v in self._raw.items() if not k.startswith(f'{path}:')}
                self._raw[key] = dict(frame=frame, names=data['names'][data['cls']].astype(str), score=data['score'], box=data['box'],
                                      points=data['points'], starts=np.searchsorted(frame, np.arange(self.registry.get_summary(sid).total_frames + 1)))
            return self._raw[key]

    # ------------------------------------------------------- filter/track
    def _candidates(self, sid, settings: dict) -> tuple[list[list[dict]], Counter, str]:
        run = self._state(sid).get('detection')
        if not run:
            raise ValueError('Run detection first')
        routes = [r for r in settings['detection']['routes'] if r['enabled']]
        if not routes:
            raise ValueError('No detection model is enabled')
        arrays = [(r, self._raw_arrays(sid, run, r['model'])) for r in routes]
        total = self.registry.get_summary(sid).total_frames; stats = Counter(); frames = []
        for i in range(total):
            per = []
            for route, a in arrays:
                lo, hi = a['starts'][i], a['starts'][i + 1]
                per.append((route, dict(names=a['names'][lo:hi], score=a['score'][lo:hi], box=a['box'][lo:hi], points=a['points'][lo:hi])))
            frames.append(filter_frame(per, settings['filter'], stats))
        return frames, stats, run

    def preview(self, sid, settings: dict) -> dict:
        settings = self.settings(sid, settings)
        frames, stats, run = self._candidates(sid, settings)
        classes = {k.split(':', 1)[1]: v for k, v in stats.items() if k.startswith('kept:')}
        return dict(detection_run=run, boxes=sum(classes.values()), classes=classes,
                    removed={k: v for k, v in stats.items() if not k.startswith('kept:')})

    def start_tracking(self, sid, settings: dict) -> dict:
        settings = self.save_settings(sid, settings)
        total = self.registry.get_summary(sid).total_frames
        run = f'trk-{stamp()}'
        return self._start(sid, 'track', lambda job: self._track(sid, run, settings, job), total, run_id=run)

    def _track(self, sid, run: str, settings: dict, job: dict) -> dict:
        poses = self.studio.poses(sid)
        if poses is None:
            raise ValueError('Tracking needs full-SE3 poses')
        adapter = self.registry.get(sid).adapter; total = self.registry.get_summary(sid).total_frames
        job['message'] = 'filter'
        frames, stats, det_run = self._candidates(sid, settings)
        times = np.array([float(adapter.get_frame_summary(i)['timestamp']) for i in range(total)])
        cfg = settings['tracking']; job['message'] = 'link'
        tracks = link_tracks(frames, times, poses, cfg)
        summaries, dropped = [], Counter()
        for obs in sorted(tracks, key=lambda o: o[0]):
            info = summarize_track([frames[i][b] for i, b in obs], cfg)
            if info is None:
                dropped['short_track_boxes'] += len(obs); dropped['short_tracks'] += 1; continue
            if 'rejected' in info:
                dropped['low_score_track_boxes'] += len(obs); dropped['low_score_tracks'] += 1; continue
            info['track_id'] = f'T{len(summaries) + 1:05d}'; info['obs'] = obs; summaries.append(info)
        try:
            world_frame = adapter.get_tracking_pose_info(0).get('world_frame')
        except Exception:
            world_frame = None
        out: list[list[dict]] = [[] for _ in range(total)]
        for info in summaries:
            for i, b in info['obs']:
                c = frames[i][b]; x, y, z, l, w, h, yaw = c['box']
                box = dict(id=f"{c['route']}-{i}-{c['k']}", class_name=info['label'], score=round(c['score'], 4),
                           center=vec((x, y, z)), size=vec(info['size']), yaw=yaw, roll=0.0, pitch=0.0, source_model=c['model'],
                           coord_frame='lidar', track_id=info['track_id'], motion_state=info['motion'], world_frame=world_frame, source_stage='detected',
                           detection=dict(route=c['route'], model_id=c['model'], original_class=c['native'], original_score=c['score'],
                                          original_size=vec((l, w, h)), detection_run=det_run),
                           tracking=dict(origin='measurement', pipeline_run=run, fixed_dimensions=True, observations=len(info['obs']),
                                         point_support=dict(points=c['points']), review_status='automatic_unreviewed'))
                box.update(to_world(poses[i], box))
                out[i].append(box)
        layer = self._layer_dir(sid, run); (layer / 'frames').mkdir(parents=True, exist_ok=True)
        save(layer / 'run.json', dict(run_id=run, status='staging', parent_layer=None, method='studio_pipeline', detection_run=det_run, config=settings))
        job['message'] = 'write'
        for i, boxes in enumerate(out):
            if job['cancel']:
                return dict(run_id=run)
            payload = dict(sequence_id=sid, frame_index=i, annotations=boxes, annotations_2d=[],
                           meta=dict(detection_completed=True, tracking_run_id=run, tracking_method='studio_pipeline'))
            (layer / 'frames' / f'{i:06d}.json').write_text(json.dumps(payload, allow_nan=False), encoding='utf-8')
            job['done'] = i + 1
        classes = Counter(); boxes = Counter(); motion = Counter()
        for info in summaries:
            classes[info['label']] += 1; boxes[info['label']] += len(info['obs']); motion[info['motion']] += 1
        report = dict(run_id=run, created=now(), detection_run=det_run, settings=settings, method='studio_pipeline',
                      totals=dict(tracks=len(summaries), boxes=sum(boxes.values()), candidates=sum(map(len, frames))),
                      classes={k: dict(tracks=classes[k], boxes=boxes[k]) for k in classes}, motion=dict(motion),
                      dropped=dict(dropped, **{k: v for k, v in stats.items() if not k.startswith('kept:')}),
                      tracks=[dict(track_id=t['track_id'], class_name=t['label'], size=vec(t['size']), motion_state=t['motion'],
                                   spread=round(t['spread'], 3), peak_score=round(t['peak'], 4), first=t['obs'][0][0], last=t['obs'][-1][0],
                                   boxes=len(t['obs'])) for t in summaries])
        save(layer / 'report.json', report)
        save(layer / 'run.json', dict(load(layer / 'run.json'), status='staged'))
        with self.lock:
            state = self._state(sid); state['tracking'] = run; self._save_state(sid, state)
        return dict(run_id=run, tracks=len(summaries), boxes=sum(boxes.values()))

    # ------------------------------------------------------------ publish
    def start_publish(self, sid) -> dict:
        state = self._state(sid); run = state.get('tracking')
        if not run or not (self._layer_dir(sid, run) / 'run.json').is_file():
            raise ValueError('Run tracking first')
        if load(self._layer_dir(sid, run) / 'run.json').get('status') != 'staged':
            raise ValueError(f'{run} is not a staged tracking result')
        return self._start(sid, 'publish', lambda job: self._publish(sid, run, job), 0, run_id=run)

    def _chain(self, sid) -> list[str]:
        chain, layer = [], self.store._active_layer(sid)
        while layer and layer not in chain:
            chain.append(layer)
            manifest = self._seq(sid) / 'tracking_runs' / layer / 'run.json'
            layer = load(manifest).get('parent_layer') if manifest.is_file() else None
        return chain

    def _publish(self, sid, run: str, job: dict, source: dict | None = None) -> dict:
        seq = self._seq(sid); total = self.registry.get_summary(sid).total_frames; layer = self._layer_dir(sid, run)
        if sum(1 for _ in (layer / 'frames').glob('*.json')) != total:
            raise ValueError('Tracking result is incomplete')
        previous = self.store._active_layer(sid); chain = self._chain(sid); tag = stamp()
        # Back up what is replaced: layer pointers, Studio history and the active layer chain.
        files = [p for p in (seq / n for n in ('active_layer.json', 'previous_active_layer.json', 'detection_source.json')) if p.is_file()]
        if (seq / 'studio').is_dir():
            files += [p for p in (seq / 'studio').rglob('*') if p.is_file()]
        for name in chain:
            files += [p for p in (seq / 'tracking_runs' / name).rglob('*') if p.is_file()]
        job['total'] = len(files)
        archive = self._project() / 'backups' / f'{self._scene(sid)}_before_{run}_{tag}.zip'; archive.parent.mkdir(parents=True, exist_ok=True)
        temp = archive.with_suffix('.tmp')
        with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            z.writestr('BACKUP.json', json.dumps(dict(sequence_id=sid, created=now(), replaced_layer=previous, layer_chain=chain, new_layer=run,
                                                      restore='Copy the files back under annotations/<sequence_id>/ and restore active_layer.json'), indent=2))
            for k, path in enumerate(files):
                z.write(path, path.relative_to(seq).as_posix()); job['done'] = k + 1
        temp.replace(archive)
        with self.studio.lock:
            if (seq / 'studio').is_dir():
                target = seq / 'studio_archive' / f'before_{run}_{tag}'; target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(seq / 'studio'), str(target))
            save(layer / 'run.json', dict(load(layer / 'run.json'), status='complete', published=now(), replaced_layer=previous))
            if previous and previous != run:
                save(seq / 'previous_active_layer.json', dict(run_id=previous))
            save(seq / 'active_layer.json', dict(run_id=run, method='studio_pipeline', report=f'tracking_runs/{run}/report.json'))
            self.store._active_layers[sid] = run; self.store._cache.pop(sid, None)
        self.store.notify_write(None)
        with self.lock:
            state = self._state(sid)
            state['published'] = (state.get('published') or []) + [dict(run_id=run, at=now(), replaced=previous, backup=archive.relative_to(self._project()).as_posix(),
                                                                         **(source or {}))]
            self._save_state(sid, state)
        if self.on_publish:
            self.on_publish(sid, run)
        return dict(run_id=run, backup=archive.relative_to(self._project()).as_posix(), replaced=previous)

    # ------------------------------------------------------ scene tracklist CSV
    def _timestamps(self, sid) -> list[float]:
        adapter = self.registry.get(sid).adapter
        return [float(adapter.get_frame_summary(i)['timestamp']) for i in range(self.registry.get_summary(sid).total_frames)]

    def export_csv(self, sid) -> tuple[str, str]:
        """(file name, CSV text) of every saved box of the active annotations."""
        scene = self._scene(sid)
        frames = self.studio.index(sid).ensure()
        return f'{scene}_tracklist_{stamp()}.csv', to_csv(scene, frames, self._timestamps(sid))

    def start_import(self, sid, text: str, name: str = '') -> dict:
        """Check a tracklist CSV, then make it the active annotations (the current ones are backed up first)."""
        frames, stats = parse_csv(text, self._scene(sid), self._timestamps(sid))
        poses = self.studio.poses(sid); run = f'csv-{stamp()}'; name = Path(name or 'tracklist.csv').name[:120]
        return self._start(sid, 'import', lambda job: self._import(sid, run, frames, stats, name, poses, job), len(frames), run_id=run, file=name, **stats)

    def _import(self, sid, run: str, frames: list[list[dict]], stats: dict, name: str, poses, job: dict) -> dict:
        try:
            world_frame = self.registry.get(sid).adapter.get_tracking_pose_info(0).get('world_frame')
        except Exception:
            world_frame = None
        layer = self._layer_dir(sid, run); (layer / 'frames').mkdir(parents=True, exist_ok=True)
        save(layer / 'run.json', dict(run_id=run, status='staging', parent_layer=None, method='csv_import', file=name))
        for i, boxes in enumerate(frames):
            if job['cancel']:
                return dict(run_id=run)
            for b in boxes:
                if poses is not None:
                    b.update(to_world(poses[i], b), world_frame=world_frame)
            payload = dict(sequence_id=sid, frame_index=i, annotations=boxes, annotations_2d=[],
                           meta=dict(detection_completed=True, tracking_run_id=run, tracking_method='csv_import'))
            (layer / 'frames' / f'{i:06d}.json').write_text(json.dumps(payload, allow_nan=False), encoding='utf-8')
            job['done'] = i + 1
        save(layer / 'report.json', dict(run_id=run, created=now(), method='csv_import', file=name, totals=dict(tracks=stats['tracks'], boxes=stats['boxes']),
                                         classes=stats['classes']))
        save(layer / 'run.json', dict(load(layer / 'run.json'), status='staged'))
        job['done'] = 0
        return self._publish(sid, run, job, dict(source='csv', file=name))
