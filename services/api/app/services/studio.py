"""Annotation Studio backend: review cases, fix suggestions and undoable edits.

The studio never changes labels on its own. Suggestions are geometry proposals
that a reviewer previews and applies; every applied edit is a logged action
with box-level before/after snapshots, undo/redo and conflict detection. Edits
go to a child version (``<time>_edits``, or the camera review's), so parent versions
stay intact. A few seconds after the last edit the active version gets a fresh
``tracklist_<time>.csv`` snapshot.
"""
from __future__ import annotations

import gzip
import io
import json
import logging
import math
import sqlite3
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
from PIL import Image

from app.services.camera_review import ReviewConflict, save
from app.services.camera_review_geometry import decode_mask, fingerprint
from app.services.studio_geometry import (FAMILY, annotation_class, box_from_cluster, fit_to_points, from_world, in_front,
                                          interpolate_world, points_in_box, to_world, wrap, xyz)
from app.services.project_layout import write_tracklist_snapshot
from app.services.studio_index import LayerIndex, pin_pose
from app.services.studio_tracklist import to_csv

log = logging.getLogger(__name__)

EDITABLE_FIELDS = ('class_name', 'center', 'size', 'yaw', 'roll', 'pitch', 'track_id', 'motion_state')
MOTION_STATES = ('static', 'dynamic', 'uncertain')
# A static object is filled into the frames where it would be seen: within the LiDAR
# tracker's range (TrackingConfig.max_range_m), ahead of the sensor and with returns inside the box.
STATIC_RANGE_M = 60.0
# Camera-review issues and decisions are re-read at most this often (other tools may write
# decisions); Studio's own decisions and frame writes refresh them at once.
REVIEW_REFRESH_S = 2.0
STATIC_MIN_POINTS = 3
# The tracklist CSV snapshot of the active version is rewritten this long after the last edit.
SNAPSHOT_DELAY_S = 5.0
CAMERA_WEIGHTS = {'ground_like_false_positive': 80, 'box_mask_misalignment': 75, 'class_mismatch': 70, 'cross_family_semantic_conflict': 65,
                  'missing_3d_candidate': 55, 'oversized_box': 55, 'undersized_box': 50}
LIDAR_WEIGHTS = {'duplicate': 62, 'class_flicker': 55, 'heading_flip': 50, 'position_jump': 50, 'yaw_jump': 46, 'possible_fragment': 45, 'weak_support': 44,
                 'size_jump': 40, 'unsupported_fill': 40, 'short_track': 35}
MASK_COLORS = {'car': (60, 180, 255), 'person': (255, 90, 120), 'bicycle': (70, 230, 150), 'bus': (255, 160, 40), 'van': (190, 110, 255),
               'motorcycle': (255, 100, 220), 'truck': (240, 220, 60)}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def L(zh: str, en: str) -> dict:
    """UI text in both languages; the client shows the active one."""
    return dict(zh=zh, en=en)


def request(kind: str, label: dict, **fields) -> dict:
    """Edit request carrying a bilingual history label."""
    return dict(kind=kind, label=label['en'], labels=label, **fields)


def family(name: str | None) -> str:
    return FAMILY.get(annotation_class(name), annotation_class(name))


class StudioConflict(ReviewConflict):
    pass


class StudioService:
    def __init__(self, store, registry, review, worker_url: str):
        self.store = store; self.registry = registry; self.review = review; self.worker_url = worker_url
        self.lock = threading.RLock(); self.indexes: dict[str, LayerIndex] = {}; self._lidar_cases: dict[str, tuple[int, list]] = {}
        self._review_cache: dict[str, dict] = {}; self._review_gen = 0; self._review_reading: set[str] = set()
        self._run_cache: dict[str, tuple] = {}; self._static_plans: dict[str, tuple] = {}
        self.snapshot_delay: float | None = SNAPSHOT_DELAY_S  # None: no automatic CSV snapshots
        self._snapshot_timers: dict[str, threading.Timer] = {}; self._snapshot_lock = threading.Lock()
        store.listeners.append(self._on_write)

    # ------------------------------------------------------------ plumbing
    def _on_write(self, sid, frame_index):
        with self.lock:
            if sid is None:
                self.indexes.clear(); self._lidar_cases.clear(); self._review_cache.clear(); self._review_gen += 1; return
            self._forget_review(sid)
            index = self.indexes.get(sid)
            if index is not None:
                index.invalidate(frame_index)
        self._schedule_snapshot(sid)

    def index(self, sid: str) -> LayerIndex:
        with self.lock:
            if sid not in self.indexes:
                self.indexes[sid] = LayerIndex(self.store, self.registry.get_summary(sid).total_frames, sid)
                self._schedule_snapshot(sid, changed=False, backfill=True)
            return self.indexes[sid]

    # ----------------------------------------------------- CSV snapshots
    def _schedule_snapshot(self, sid, changed: bool = True, backfill: bool = False) -> None:
        """``snapshot_delay`` seconds after the last call: rewrite the active version's tracklist CSV
        (``changed``) and write the missing ones of complete versions (``backfill``)."""
        if self.snapshot_delay is None:
            return
        with self._snapshot_lock:
            old = self._snapshot_timers.pop(sid, None)
            if old is not None:
                old.cancel(); changed = changed or old.flags[0]; backfill = backfill or old.flags[1]
            timer = threading.Timer(self.snapshot_delay, self._snapshot_job, args=(sid, self.store.project_root, changed, backfill))
            timer.daemon = True; timer.flags = (changed, backfill); self._snapshot_timers[sid] = timer
            timer.start()

    def _snapshot_job(self, sid, root, changed: bool, backfill: bool) -> None:
        with self._snapshot_lock:
            self._snapshot_timers.pop(sid, None)
        try:
            if self.store.project_root != root:
                return  # another project was opened meanwhile
            if changed:
                self.write_snapshot(sid)
            if backfill:
                self.backfill_snapshots(sid)
        except Exception:  # a snapshot is a convenience copy; never break editing
            log.exception('Tracklist snapshot of %s failed', sid)

    def _timestamps(self, sid) -> list[float]:
        adapter = self.registry.get(sid).adapter
        return [float(adapter.get_frame_summary(i)['timestamp']) for i in range(self.registry.get_summary(sid).total_frames)]

    def write_snapshot(self, sid, version: str | None = None):
        """tracklist_<time>.csv in ``version`` (default: the active one) of every box it shows; None when it has no boxes."""
        active = self.store._active_layer(sid)
        version = version or active
        if not version:
            return None
        if version == active:
            frames = self.index(sid).ensure()
        else:
            frames = LayerIndex(self.store, self.registry.get_summary(sid).total_frames, sid, top=version).ensure()
        if not any(frames):
            return None
        text = to_csv(self.registry.get_summary(sid).name, frames, self._timestamps(sid))
        return write_tracklist_snapshot(self.store.scene(sid).version_dir(version), text)

    def backfill_snapshots(self, sid) -> list[str]:
        """Snapshots for the complete versions that have none yet (e.g. after migrating a project)."""
        scene = self.store.scene(sid); done = []
        for version in scene.list_versions():
            if scene.read_version(version).get('status') == 'complete' and scene.latest_tracklist(version) is None:
                if self.write_snapshot(sid, version):
                    done.append(version)
        return done

    def _review(self, sid):
        """(db, paths) for the camera review run, or None when there is none for the active layers."""
        try:
            data, run, cfg, active = self.review.locate(sid)
        except (FileNotFoundError, ValueError):
            return None
        if not active or active.get('status') != 'complete' or not self._review_bound(sid, cfg):
            return None
        return self.review.connect(sid)

    def _review_bound(self, sid, cfg) -> bool:
        """A review describes the boxes of the layer it analysed: only use it while that layer is active."""
        return cfg.get('input_tracking_run') in self.index(sid)._layers()

    def _history_db(self, sid) -> sqlite3.Connection:
        path = self.store.scene(sid).history_db
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path, timeout=30); db.row_factory = sqlite3.Row
        db.executescript('''CREATE TABLE IF NOT EXISTS actions(id TEXT PRIMARY KEY,created TEXT,kind TEXT,label TEXT,status TEXT,frames TEXT,payload TEXT);
            CREATE TABLE IF NOT EXISTS case_decisions(case_id TEXT PRIMARY KEY,status TEXT,action_id TEXT,note TEXT);''')
        return db

    def poses(self, sid) -> np.ndarray | None:
        adapter = self.registry.get(sid).adapter
        try:
            if hasattr(adapter, '_load_tracking_odometry'):
                adapter._load_tracking_odometry()
                return np.asarray(adapter._tracking_poses, dtype=float)
            stacked = [adapter.get_tracking_pose(i) for i in range(self.registry.get_summary(sid).total_frames)]
            return None if any(p is None for p in stacked) else np.asarray(stacked, dtype=float)
        except (ValueError, FileNotFoundError, AttributeError):
            return None

    def _points(self, sid, frame_index: int) -> np.ndarray:
        """Deskewed LiDAR returns of a frame (x, y, z) from the adapter's point cache."""
        return np.load(self.registry.get(sid).adapter.get_inference_pointcloud_path(frame_index), allow_pickle=False)[:, :3]

    def static_span(self, sid, track_id: str, w, q, size, max_range: float = STATIC_RANGE_M, min_points: int = STATIC_MIN_POINTS) -> dict:
        """Frames without a box of ``track_id`` where the object, pinned at map pose (w, q), would be seen.

        Seen means within the tracker's range and ahead of the sensor (``in_front``), with at least
        ``min_points`` returns inside the box, and not already covered by another track (those
        frames are reported as ``overlaps``).
        """
        poses = self.poses(sid)
        if poses is None:
            raise ValueError('Pinning a static track needs full-SE3 poses')
        index = self.index(sid); frames = index.ensure()
        have = {f for f, _ in index.track_rows(track_id)}
        w = np.asarray(w, dtype=float); size = {k: float(size[k]) for k in 'xyz'}
        local = np.einsum('nji,nj->ni', poses[:, :3, :3], w[None] - poses[:, :3, 3])
        near = np.nonzero(np.hypot(local[:, 0], local[:, 1]) <= max_range)[0]
        reach = max(0.8, 0.6 * min(size['x'], size['y'])); radius = math.hypot(size['x'], size['y']) / 2 + 0.5
        fill, overlaps, hidden = [], {}, 0
        for f in (int(i) for i in near):
            if f in have:
                continue
            box = dict(from_world(poses[f], w, q), size=size); c = xyz(box['center'])
            if not in_front(box):
                continue
            other = next((r['track_id'] for r in frames[f] if r.get('track_id') and r['track_id'] != track_id
                          and math.hypot(r['c'][0] - c[0], r['c'][1] - c[1]) < reach), None)
            if other:
                overlaps.setdefault(other, []).append(f)
                continue
            pts = self._points(sid, f)
            pts = pts[(np.abs(pts[:, 0] - c[0]) < radius) & (np.abs(pts[:, 1] - c[1]) < radius)]
            if int(points_in_box(pts, box).sum()) < min_points:
                hidden += 1
                continue
            fill.append(f)
        return dict(track_id=track_id, fill=fill, overlaps=overlaps, hidden=hidden, existing=len(have), max_range=max_range, min_points=min_points)

    def poses_bytes(self, sid) -> bytes:
        poses = self.poses(sid)
        if poses is None:
            raise FileNotFoundError('No full-SE3 tracking poses for this sequence')
        return poses.astype(np.float32).tobytes()

    # ----------------------------------------------------------- overview
    def session(self, sid) -> dict:
        summary = self.registry.get_summary(sid); index = self.index(sid); index.ensure()
        layers = [layer for layer in index._layers() if layer]
        review = None
        try:
            data, run, cfg, active = self.review.locate(sid)
            review = dict(run_id=cfg['run_id'], input_layer=cfg['input_tracking_run'], analysis_version=(active or {}).get('version'),
                          complete=bool(active and active.get('status') == 'complete'), bound=self._review_bound(sid, cfg), prompts=cfg['prompts'],
                          limits={k: cfg.get(k) for k in ('max_review_distance_m', 'min_review_distance_m', 'fov_margin_px', 'min_visible_points')})
        except (FileNotFoundError, ValueError):
            pass
        return dict(sequence=summary.model_dump(), layers=dict(active=layers[0] if layers else None, chain=layers), review=review,
                    poses=self.poses(sid) is not None, classes=sorted({b['class_name'] for f in index.frames for b in f}))

    def overview(self, sid) -> dict:
        index = self.index(sid); frames = index.ensure(); n = len(frames)
        out = dict(frames=n, boxes=[len(f) for f in frames], manual=[sum(b['manual'] for b in f) for f in frames],
                   problem=[0] * n, missing=[0] * n, supported=[0] * n, uncertain=[0] * n, decided=[0] * n, lidar=[0] * n)
        conn = self._review(sid)
        if conn:
            db, _ = conn
            try:
                for i, cat, typ, status, count in db.execute("""SELECT i.frame_index,i.category,i.issue_type,COALESCE(d.status,'pending'),COUNT(*)
                        FROM issues i LEFT JOIN manual.decisions d ON i.id=d.issue_id GROUP BY 1,2,3,4"""):
                    if i is None or not 0 <= i < n:
                        continue
                    if status != 'pending':
                        out['decided'][i] += count
                    elif cat == 'problem':
                        out['missing' if typ == 'missing_3d_candidate' else 'problem'][i] += count
                    elif cat in ('supported', 'uncertain'):
                        out[cat][i] += count
            finally:
                db.close()
        decided = self._case_decisions(sid)
        for case in self._lidar(sid):
            if decided.get(case['id'], 'pending') == 'pending':
                for f in case['frames']:
                    out['lidar'][f] += 1
        try:
            adapter = self.registry.get(sid).adapter; adapter._load_tracking_odometry()
            out['nav_review'] = [bool(x) for x in adapter._tracking_pose_review]
        except (AttributeError, ValueError, FileNotFoundError):
            out['nav_review'] = None
        return out

    def _case_decisions(self, sid) -> dict[str, str]:
        db = self._history_db(sid)
        try:
            return {r[0]: r[1] for r in db.execute('SELECT case_id,status FROM case_decisions')}
        finally:
            db.close()

    def _lidar(self, sid) -> list[dict]:
        index = self.index(sid); index.ensure()
        with self.lock:
            cached = self._lidar_cases.get(sid)
            if cached and cached[0] == index.generation:
                return cached[1]
        cases = []
        for c in index.lidar_checks():
            frames = c['frames']
            cases.append(dict(c, id=f'lidar:{c["rule"]}:{c["track_id"]}:{frames[0] if frames else 0}', source='lidar', kind='track',
                              first=frames[0] if frames else 0, last=frames[-1] if frames else 0, types={c['rule']: len(frames)},
                              priority=LIDAR_WEIGHTS.get(c['rule'], 30) + min(10, len(frames) // 5), keyframe=dict(frame_index=frames[len(frames) // 2] if frames else 0)))
        with self.lock:
            self._lidar_cases[sid] = (index.generation, cases)
        return cases

    def cases(self, sid, status='pending', source='all', search='') -> dict:
        items = []
        conn = self._review(sid) if source in ('all', 'camera') else None
        if conn:
            db, _ = conn
            try:
                tracks = {r[0]: (r[1], r[2]) for r in db.execute('SELECT track_id,category,good_views FROM audit.tracks')}
                rows = db.execute("""SELECT i.id,i.frame_index,i.track_id,i.class_name,i.issue_type,COALESCE(d.status,'pending'),
                        json_extract(i.payload,'$.candidate_group_id'),json_extract(i.payload,'$.candidate_group_hits'),
                        COALESCE(json_extract(i.payload,'$.metrics.score'),json_extract(i.payload,'$.metrics.camera_score'),0)
                        FROM issues i LEFT JOIN manual.decisions d ON i.id=d.issue_id WHERE i.category='problem'""").fetchall()
            finally:
                db.close()
            groups: dict[str, dict] = {}
            static = self._static_tracks(sid)
            for iid, frame, tid, cls, typ, decision, group, hits, score in rows:
                if tid and tid in static:
                    continue
                key = tid or group or iid
                g = groups.setdefault(key, dict(id='cam:' + key, source='camera', kind='track' if tid else 'missing', track_id=tid, group_id=group,
                                                class_name=annotation_class(cls), types={}, frames=set(), issue_ids=[], pending_ids=[], best=None, hits=hits or 0))
                g['types'][typ] = g['types'].get(typ, 0) + 1; g['frames'].add(frame); g['issue_ids'].append(iid)
                if decision == 'pending':
                    g['pending_ids'].append(iid); g.setdefault('open_types', {}); g['open_types'][typ] = g['open_types'].get(typ, 0) + 1
                    if g['best'] is None or score > g['best'][0]:
                        g['best'] = (score, iid, frame)
            for g in groups.values():
                frames = sorted(g.pop('frames')); best = g.pop('best'); category, views = tracks.get(g['track_id'], (None, 0))
                weight = max(CAMERA_WEIGHTS.get(t, 40) for t in g['types']) + (15 if g['kind'] == 'missing' and g['hits'] >= 3 else 0)
                g.update(frames=frames, first=frames[0], last=frames[-1], issues=len(g['issue_ids']), pending=len(g['pending_ids']),
                         status='pending' if g['pending_ids'] else 'done', track_category=category, good_views=views,
                         priority=weight + min(20, 2 * len(g['pending_ids'])) + (15 if category == 'problem' else 0),
                         keyframe=dict(issue_id=best[1], frame_index=best[2]) if best else dict(issue_id=g['issue_ids'][0], frame_index=frames[0]))
                items.append(g)
        if source in ('all', 'lidar'):
            decided = self._case_decisions(sid)
            for c in self._lidar(sid):
                state = decided.get(c['id'], 'pending')
                items.append(dict(c, status='pending' if state == 'pending' else 'done', decision=state, pending=1 if state == 'pending' else 0, issues=len(c['frames'])))
        if status != 'all':
            items = [c for c in items if c['status'] == status]
        if search:
            needle = search.lower()
            items = [c for c in items if needle in str(c.get('track_id') or c.get('group_id') or '').lower() or needle in str(c.get('class_name')).lower()]
        items.sort(key=lambda c: (-c['priority'], c['first']))
        return dict(total=len(items), items=items)

    def _review_state(self, sid) -> dict:
        """Camera issues grouped by frame, their decisions and the LiDAR case decisions.

        Opening the review databases costs tens of milliseconds on the Windows bind mount,
        too much per frame during playback, so everything is read in one go and reused;
        an expired copy keeps being served while a fresh one is read in the background.
        """
        with self.lock:
            cached = self._review_cache.get(sid)
            if cached is not None:
                if time.monotonic() - cached['read'] >= REVIEW_REFRESH_S and sid not in self._review_reading:
                    self._review_reading.add(sid)
                    threading.Thread(target=self._read_review, args=(sid,), daemon=True).start()
                return cached
            self._review_reading.add(sid)
        return self._read_review(sid)

    def _read_review(self, sid) -> dict:
        with self.lock:
            gen = self._review_gen
        try:
            rows: dict[int, list] = {}; decisions: dict[str, str] = {}
            conn = self._review(sid)
            if conn:
                db, _ = conn
                try:
                    for iid, f, tid, cls, cat, payload in db.execute('SELECT id,frame_index,track_id,class_name,category,payload FROM issues'):
                        rows.setdefault(f, []).append((iid, tid, cls, cat, payload))
                    decisions = {r[0]: r[1] for r in db.execute('SELECT issue_id,status FROM manual.decisions')}
                finally:
                    db.close()
            state = dict(read=time.monotonic(), rows=rows, decisions=decisions, cases=self._case_decisions(sid))
            with self.lock:
                if self._review_gen == gen:  # a decision written meanwhile makes this read stale
                    self._review_cache[sid] = state
            return state
        finally:
            with self.lock:
                self._review_reading.discard(sid)

    def _forget_review(self, sid) -> None:
        with self.lock:
            self._review_gen += 1; self._review_cache.pop(sid, None)

    def frame_issues(self, sid, frame_index: int) -> dict:
        out = []
        state = self._review_state(sid)
        rows = state['rows'].get(frame_index, [])
        static = self._static_tracks(sid)
        rows = [r for r in rows if not (r[1] and r[1] in static)]
        if rows:
            current = {b['id']: fingerprint(b) for b in (self.store._read_frame_payload(sid, frame_index) or {}).get('annotations', [])}
            for iid, tid, cls, cat, payload in rows:
                decision = state['decisions'].get(iid, 'pending')
                p = json.loads(payload); m = p.get('metrics') or {}
                aid = p.get('annotation_id')
                out.append(dict(id=iid, source='camera', annotation_id=aid, track_id=tid, class_name=cls, category=cat, issue_types=p.get('issue_types', []),
                                status=decision, stale=bool(aid and aid in current and p.get('annotation_hash') and current[aid] != p['annotation_hash']),
                                missing_box=bool(aid and aid not in current), candidate_box=p.get('candidate_box'), group_id=p.get('candidate_group_id'),
                                mask_ratio=m.get('point_in_instance_mask_ratio'), coverage=m.get('mask_point_coverage'), camera_score=m.get('score', m.get('camera_score')),
                                camera_class=(p.get('matched_instance') or {}).get('class_name'), distance=m.get('distance_m'), reasons=p.get('reasons', [])))
        decided = state['cases']
        for c in self._lidar(sid):
            if frame_index in c['frames']:
                out.append(dict(id=c['id'], source='lidar', track_id=c['track_id'], class_name=c['class_name'], category='problem', issue_types=[c['rule']],
                                status=decided.get(c['id'], 'pending')))
        return dict(frame_index=frame_index, issues=out)

    def frame_boxes(self, sid, frame_index: int) -> dict:
        payload = self.store._read_frame_payload(sid, frame_index) or {}
        boxes = [dict(b, _rev=fingerprint(b)) for b in payload.get('annotations', [])]
        index = self.index(sid); index.ensure()
        return dict(frame_index=frame_index, layer=index.source[frame_index] if frame_index < len(index.source) else None, boxes=boxes)

    def tracks(self, sid, search='', limit=2000) -> list[dict]:
        rows = []
        for t in self.index(sid).tracks().values():
            if search and search.lower() not in t['track_id'].lower() and search.lower() not in t['class_name'].lower():
                continue
            rows.append({k: v for k, v in t.items() if k != 'frames'})
        rows.sort(key=lambda t: (t['first'], t['track_id']))
        return rows[:limit]

    def _static_tracks(self, sid) -> set[str]:
        return {tid for tid, t in self.index(sid).tracks().items() if t['motion'] == 'static'}

    def objects(self, sid) -> dict:
        """Every track with its motion and open / resolved problems, plus camera-seen objects without a box."""
        index = self.index(sid); tracks = index.tracks()
        out = {tid: dict({k: v for k, v in t.items() if k != 'frames'}, kind='track', open={}, resolved=0, pending_ids=[], case_ids=[], priority=0, focus=t['first'])
               for tid, t in tracks.items()}
        missing = []
        for c in self.cases(sid, 'all', 'all')['items']:
            if c['source'] == 'camera' and c['kind'] == 'missing':
                missing.append(dict(c, track_id=None))
                continue
            o = out.get(c['track_id'])
            if o is None:
                continue
            if c['source'] == 'camera':
                for typ, n in (c.get('open_types') or {}).items():
                    o['open'][typ] = o['open'].get(typ, 0) + n
                o['pending_ids'] += c.get('pending_ids') or []; o['resolved'] += c['issues'] - c['pending']
            elif c['status'] == 'pending':
                o['open'][c['rule']] = o['open'].get(c['rule'], 0) + len(c['frames']); o['case_ids'].append(c['id'])
            else:
                o['resolved'] += 1
            if c['status'] == 'pending' and c['priority'] > o['priority']:
                o['priority'] = c['priority']; o['focus'] = c['keyframe']['frame_index']
        for o in out.values():
            o['status'] = 'open' if o['open'] else 'resolved' if o['resolved'] else 'clean'
        items = sorted(out.values(), key=lambda o: (-o['priority'], o['first'], o['track_id']))
        return dict(tracks=items, missing=missing)

    def pin(self, sid, track_id: str) -> dict:
        """One map pose for a static object: median position, the most common heading, median size."""
        rows = [r for _, r in self.index(sid).track_rows(track_id) if r.get('w') and r.get('q')]
        if not rows:
            raise ValueError('The track has no map-frame boxes to pin')
        w, q = pin_pose(rows)
        size = np.median(np.array([r['s'] for r in rows]), axis=0)
        cls = Counter(r['class_name'] for r in rows).most_common(1)[0][0]
        return dict(track_id=track_id, w=w.tolist(), q=q, size=dict(zip('xyz', size.tolist())), class_name=cls)

    def static_plan(self, sid) -> dict:
        """Read-only: pin every static track and find the frames it is seen in without a box (one pass over the frames)."""
        poses = self.poses(sid)
        if poses is None:
            raise ValueError('Pinning static tracks needs full-SE3 poses')
        index = self.index(sid); frames = index.ensure(); tracks = index.tracks(); generation = index.generation
        pins = {}
        for tid, t in tracks.items():
            if t['motion'] == 'static':
                try:
                    pins[tid] = self.pin(sid, tid)
                except ValueError:
                    continue
        ids = list(pins); fill = {tid: [] for tid in ids}; overlaps = {tid: {} for tid in ids}
        if ids:
            W = np.array([pins[tid]['w'] for tid in ids])
            local = np.einsum('fji,fpj->fpi', poses[:, :3, :3], W[None] - poses[:, None, :3, 3])
            near = np.hypot(local[..., 0], local[..., 1]) <= STATIC_RANGE_M
            for f in np.nonzero(near.any(axis=1))[0]:
                f = int(f); here = {r.get('track_id') for r in frames[f]}
                todo = [ids[k] for k in np.nonzero(near[f])[0] if ids[k] not in here]
                if not todo:
                    continue
                pts = None
                for tid in todo:
                    pin = pins[tid]; box = dict(from_world(poses[f], pin['w'], pin['q']), size=pin['size']); c = xyz(box['center'])
                    if not in_front(box):
                        continue
                    reach = max(0.8, 0.6 * min(pin['size']['x'], pin['size']['y']))
                    other = next((r['track_id'] for r in frames[f] if r.get('track_id') and math.hypot(r['c'][0] - c[0], r['c'][1] - c[1]) < reach), None)
                    if other:
                        overlaps[tid].setdefault(other, []).append(f)
                        continue
                    if pts is None:
                        pts = self._points(sid, f)
                    radius = math.hypot(pin['size']['x'], pin['size']['y']) / 2 + 0.5
                    near_pts = pts[(np.abs(pts[:, 0] - c[0]) < radius) & (np.abs(pts[:, 1] - c[1]) < radius)]
                    if int(points_in_box(near_pts, box).sum()) >= STATIC_MIN_POINTS:
                        fill[tid].append(f)
        per_track = [dict(track_id=tid, fill=fill[tid], overlaps=overlaps[tid], existing=tracks[tid]['count']) for tid in ids]
        plan = dict(tracks=len(ids), boxes=sum(tracks[tid]['count'] for tid in ids), filled=sum(len(v) for v in fill.values()),
                    overlaps=sum(1 for tid in ids if overlaps[tid]), per_track=per_track)
        with self.lock:
            self._static_plans[sid] = (generation, pins, plan)
        return plan

    def static_apply(self, sid) -> dict:
        """Pin every static track and fill it into the frames it is seen in, as one undoable action."""
        with self.lock:
            cached = self._static_plans.get(sid)
        if not cached or cached[0] != self.index(sid).generation:
            self.static_plan(sid)
            with self.lock:
                cached = self._static_plans[sid]
        _, pins, plan = cached
        if not pins:
            raise ValueError('No static tracks to pin')
        fills = {t['track_id']: t['fill'] for t in plan['per_track']}
        ops = [dict(op='set_static', track_id=tid, w=pin['w'], q=pin['q'], size=pin['size'], class_name=pin['class_name'], fill_frames=fills.get(tid, []))
               for tid, pin in pins.items()]
        label = L(f'固定 {len(pins)} 个静止物体，补 {plan["filled"]} 帧', f'Pin {len(pins)} static objects, fill {plan["filled"]} frames')
        return self.edit(sid, dict(kind='static_pin', label=label['en'], labels=label, track_ops=ops))

    def track(self, sid, track_id: str) -> dict:
        index = self.index(sid); info = index.tracks().get(track_id)
        if info is None:
            raise KeyError(track_id)
        boxes = [dict(frame=i, **row) for i, row in index.track_rows(track_id)]
        issues = []
        conn = self._review(sid)
        if conn:
            db, _ = conn
            try:
                issues = [dict(id=r[0], frame=r[1], category=r[2], type=r[3], status=r[4]) for r in db.execute(
                    """SELECT i.id,i.frame_index,i.category,i.issue_type,COALESCE(d.status,'pending') FROM issues i
                       LEFT JOIN manual.decisions d ON i.id=d.issue_id WHERE i.track_id=? ORDER BY i.frame_index""", (track_id,))]
            finally:
                db.close()
        decided = self._case_decisions(sid)
        checks = [dict(id=c['id'], rule=c['rule'], frames=c['frames'], detail=c.get('detail'), merge_into=c.get('merge_into'), status=decided.get(c['id'], 'pending'))
                  for c in self._lidar(sid) if c['track_id'] == track_id]
        return dict({k: v for k, v in info.items() if k != 'frames'}, boxes=boxes, issues=issues, checks=checks,
                    camera_checks=info['motion'] != 'static')

    # ------------------------------------------------------------ evidence
    def _segmentation(self, sid, frame_index):
        # Locating the run reads JSON over the bind mount; cache it briefly (masks are read per frame).
        with self.lock:
            hit = self._run_cache.get(sid)
        if hit is None or time.monotonic() - hit[0] > REVIEW_REFRESH_S:
            hit = (time.monotonic(), self.review.locate(sid)[1])
            with self.lock:
                self._run_cache[sid] = hit
        path = hit[1] / 'segmentation' / f'{frame_index:06d}.json.gz'
        if not path.is_file():
            raise FileNotFoundError(f'No camera instance segmentation for frame {frame_index}')
        return json.loads(gzip.decompress(path.read_bytes()))

    def instances(self, sid, frame_index: int) -> dict:
        seg = self._segmentation(sid, frame_index)
        rows = [dict(id=a['id'], class_name=a['class_name'], score=a['score'], bbox=[a['bbox_2d'][k] for k in ('x1', 'y1', 'x2', 'y2')],
                     prompt=a.get('text_prompt') or a['class_name'],
                     polygons=[[[round(x), round(y)] for x, y in poly] for poly in a.get('mask_polygons') or []]) for a in seg.get('annotations', [])]
        return dict(frame_index=frame_index, image_size=seg.get('image_size') or [1936, 1216], model=seg.get('model_id') or seg.get('source_model'), instances=rows)

    def instances_png(self, sid, frame_index: int) -> bytes:
        seg = self._segmentation(sid, frame_index); w, h = seg.get('image_size') or [1936, 1216]
        rgba = np.zeros((h, w, 4), np.uint8)
        for a in sorted(seg.get('annotations', []), key=lambda a: a['score']):
            mask = decode_mask(a); color = MASK_COLORS.get(a['class_name'], (200, 200, 200))
            rgba[mask] = (*color, 120)
            edge = mask ^ np.pad(mask, 1)[2:, 1:-1] | mask ^ np.pad(mask, 1)[1:-1, 2:]
            rgba[edge & mask] = (*color, 255)
        out = io.BytesIO(); Image.fromarray(rgba, 'RGBA').save(out, format='PNG', optimize=False, compress_level=3)
        return out.getvalue()

    def evaluate(self, sid, frame_index: int, box: dict) -> dict:
        frame, _ = self.review.frame_review(sid, frame_index)
        box = dict(box, id=box.get('id') or 'draft', class_name=annotation_class(box.get('class_name')))
        return self._compact_eval(frame.evaluate_box(box))

    @staticmethod
    def _compact_eval(r: dict) -> dict:
        m = r.get('metrics') or {}
        return dict(category=r['category'], issue_types=r['issue_types'], reasons=r['reasons'], good_view=m.get('good_view'),
                    mask_ratio=m.get('point_in_instance_mask_ratio'), coverage=m.get('mask_point_coverage'), camera_score=m.get('score'),
                    camera_class=m.get('class_name'), visible_points=m.get('visible_nonground_points'), points=m.get('points_in_3dbox'), distance=m.get('distance_m'))

    # --------------------------------------------------------- suggestions
    def issue(self, sid, issue_id: str) -> dict:
        if issue_id.startswith('lidar:'):
            case = next((c for c in self._lidar(sid) if c['id'] == issue_id), None)
            if case is None:
                raise KeyError(issue_id)
            return dict(case, status=self._case_decisions(sid).get(issue_id, 'pending'))
        row, _ = self.review.issue(sid, issue_id)
        row.pop('annotation', None)
        return row

    def suggest(self, sid, issue_id: str) -> dict:
        if issue_id.startswith('lidar:'):
            return self._suggest_lidar(sid, issue_id)
        row, paths = self.review.issue(sid, issue_id)
        i = row['frame_index']; types = set(row.get('issue_types') or [])
        frame, _ = self.review.frame_review(sid, i)
        payload = self.store._read_frame_payload(sid, i) or {}
        box = next((b for b in payload.get('annotations', []) if b['id'] == row.get('annotation_id')), None)
        matched = row.get('matched_instance') or {}
        inst = next((o for o in frame.objects if o['id'] == matched.get('instance_id', matched.get('id'))), None)
        cluster = frame.points[inst['point_ids']] if inst is not None and len(inst['point_ids']) else np.zeros((0, 3))
        options = []; before = self._compact_eval(frame.evaluate_box(box)) if box else None
        pose = self._pose(sid, i)

        def geometry(label, detail, policy, pts, confidence):
            if box is None or len(pts) < 3:
                return
            try:
                fitted = fit_to_points(box, pts, policy)
            except ValueError:
                return
            after = self._compact_eval(frame.evaluate_box(fitted))
            ops = [dict(op='update', id=box['id'], rev=fingerprint(box), set={k: fitted[k] for k in ('center', 'size')})]
            options.append(dict(id=f'{policy}-frame', kind='geometry', scope='frame', label=label, detail=detail, confidence=confidence,
                                preview=dict(fitted, id='suggest-' + box['id']), before=before, after=after,
                                request=request('apply_suggestion', label, changes=[dict(frame_index=i, ops=ops)])))
            if box.get('track_id') and np.abs(xyz(fitted['size']) - xyz(box['size'])).max() > 0.05:
                track_label = L(label['zh'] + '（尺寸同步整条轨迹）', label['en'] + ' (size for the whole track)')
                options.append(dict(id=f'{policy}-track', kind='geometry', scope='track', label=track_label, confidence=confidence,
                                    detail=L('当前帧更新位置与尺寸；整条轨迹使用相同尺寸（混合流水线中轨迹尺寸固定）。',
                                             'Moves and resizes this frame; the whole track gets the same size (track sizes are fixed in the hybrid pipeline).'),
                                    preview=dict(fitted, id='suggest-' + box['id']), before=before, after=after,
                                    request=request('apply_suggestion', track_label, changes=[dict(frame_index=i, ops=ops)],
                                                    track_ops=[dict(op='set_size', track_id=box['track_id'], size=fitted['size'], skip_frames=[i])])))

        if box is not None and 'undersized_box' in types:
            geometry(L('扩展框以覆盖相机实例的深度点', 'Grow the box over the instance depth points'),
                     L('相机实例的前景深度点有相当部分落在框外；按框朝向扩展，被遮挡一侧保持锚定可见面。',
                       'Much of the camera instance foreground lies outside the box; grow along the box axes, keeping the visible face anchored.'),
                     'grow', cluster, 'medium')
        if box is not None and 'box_mask_misalignment' in types:
            geometry(L('平移框到相机实例的点簇', 'Move the box onto the instance cluster'),
                     L('框内点几乎不在实例掩膜中，但2D框重叠；保持尺寸与朝向，把框移到实例深度点上。',
                       'Almost no box returns fall inside the mask although the 2D boxes overlap; keep size and heading, move onto the instance returns.'),
                     'keep', cluster, 'medium')
        if box is not None and 'oversized_box' in types:
            inside = cluster[points_in_box(cluster, box, 0.3)] if len(cluster) else cluster
            geometry(L('收紧框到实例点', 'Tighten the box to the instance'),
                     L('框内大量点不属于该实例；只收紧点云覆盖到的方向，遮挡方向保持原尺寸。',
                       'Many box returns are not part of the instance; tighten only along covered axes, keep occluded extents.'),
                     'tight', inside, 'low')
        camera_class = annotation_class(matched.get('class_name'))
        if box is not None and types & {'class_mismatch', 'cross_family_semantic_conflict'} and camera_class and camera_class != annotation_class(box['class_name']):
            share = self._track_class_share(sid, box.get('track_id'), camera_class)
            ops = [dict(op='update', id=box['id'], rev=fingerprint(box), set=dict(class_name=camera_class))]
            label = L(f'当前帧类别改为 {camera_class}', f'Set this frame to {camera_class}')
            score = matched.get('score', 0)
            options.append(dict(id='class-frame', kind='class', scope='frame', label=label, confidence='medium',
                                detail=L(f'相机实例（分数 {score:.2f}）与框内点吻合但类别为 {camera_class}。',
                                         f'The camera instance (score {score:.2f}) matches the box returns but says {camera_class}.'),
                                request=request('apply_suggestion', label, changes=[dict(frame_index=i, ops=ops)])))
            if box.get('track_id'):
                label = L(f'整条轨迹改为 {camera_class}', f'Set the whole track to {camera_class}')
                options.append(dict(id='class-track', kind='class', scope='track', label=label, confidence='high' if share['share'] >= 0.6 else 'low',
                                    detail=L(f'该轨迹 {share["views"]} 次有效相机观察中 {share["agree"]} 次为 {camera_class}（{share["share"]:.0%}）。',
                                             f'{share["agree"]} of {share["views"]} good camera views of this track say {camera_class} ({share["share"]:.0%}).'),
                                    request=request('apply_suggestion', label, track_ops=[dict(op='set_class', track_id=box['track_id'], class_name=camera_class)])))
        if box is not None and 'ground_like_false_positive' in types:
            label = L('删除该框（地面状点簇）', 'Delete this box (ground-like returns)')
            options.append(dict(id='delete-frame', kind='delete', scope='frame', label=label, confidence='medium',
                                detail=L('框内点几乎在同一高度且相机无对应实例，像是路面或低矮结构。',
                                         'Returns are almost flat and no camera instance matches; looks like road surface or a low structure.'),
                                request=request('apply_suggestion', label, changes=[dict(frame_index=i, ops=[dict(op='delete', id=box['id'], rev=fingerprint(box))])])))
        if box is None and 'missing_3d_candidate' in types and len(cluster) >= 3:
            options.extend(self._missing_options(sid, row, frame, cluster, payload, pose))
        if box is not None and row.get('track_id'):
            label = L(f'整条轨迹 {row["track_id"]} 为误检，删除', f'Delete track {row["track_id"]} as a false positive')
            options.append(dict(id='delete-track', kind='delete', scope='track', label=label, confidence='low',
                                detail=L('仅在多帧证据都显示该目标不存在时使用。', 'Only when evidence across frames shows the object does not exist.'),
                                request=request('delete_track', label, track_ops=[dict(op='delete', track_id=row['track_id'])])))
        return dict(issue_id=issue_id, frame_index=i, types=sorted(types), before=before, camera_class=camera_class or None, options=options)

    def _track_class_share(self, sid, track_id, cls) -> dict:
        conn = self._review(sid)
        if not conn or not track_id:
            return dict(views=0, agree=0, share=0.0)
        db, _ = conn
        try:
            rows = db.execute("""SELECT json_extract(payload,'$.matched_instance.class_name') FROM issues WHERE track_id=?
                                 AND json_extract(payload,'$.metrics.good_view')=1""", (track_id,)).fetchall()
        finally:
            db.close()
        names = [annotation_class(r[0]) for r in rows if r[0]]
        agree = sum(n == cls for n in names)
        return dict(views=len(names), agree=agree, share=agree / len(names) if names else 0.0)

    def _pose(self, sid, i):
        poses = self.poses(sid)
        return None if poses is None else poses[i]

    def _missing_options(self, sid, row, frame, cluster, payload, pose) -> list[dict]:
        i = row['frame_index']; cls = annotation_class(row.get('class_name')); options = []
        boxes = payload.get('annotations', [])
        center = np.median(cluster[:, :3], axis=0)
        neighbours = sorted(boxes, key=lambda b: np.linalg.norm(xyz(b['center'])[:2] - center[:2]))
        reference = next((b.get('yaw', 0) for b in neighbours if family(b['class_name']) == family(cls) and np.linalg.norm(xyz(b['center'])[:2] - center[:2]) < 15), None)
        proposal = box_from_cluster(cluster, cls, reference)
        after = self._compact_eval(frame.evaluate_box(dict(proposal, id='candidate')))
        # A nearby existing box that does not cover the cluster may simply be misplaced.
        for b in neighbours[:2]:
            if np.linalg.norm(xyz(b['center'])[:2] - center[:2]) < 3.5 and family(b['class_name']) == family(cls):
                moved = fit_to_points(b, cluster, 'keep')
                name = b.get('track_id') or b['id']
                label = L(f'移动已有框 {name} 到该点簇', f'Move existing box {name} onto this cluster')
                options.append(dict(id='move-' + b['id'], kind='geometry', scope='frame', confidence='medium', label=label,
                                    detail=L('附近已有同类框但未覆盖该实例；可能是已有框错位而非漏检。',
                                             'A nearby box of the same family does not cover the instance; it may be misplaced rather than missing.'),
                                    preview=dict(moved, id='suggest-' + b['id']), after=self._compact_eval(frame.evaluate_box(moved)),
                                    request=dict(kind='apply_suggestion', label=label['en'], labels=label,
                                                 changes=[dict(frame_index=i, ops=[dict(op='update', id=b['id'], rev=fingerprint(b), set={k: moved[k] for k in ('center', 'size', 'yaw')})])])))
        extension = self._track_extension(sid, i, center, cls, pose, {b.get('track_id') for b in boxes}) if pose is not None else None
        if extension:
            box, info = extension
            near_before = info['before'] + 1 if info['before'] is not None else '-'
            near_after = info['after'] + 1 if info['after'] is not None else '-'
            options.append(dict(id='extend-' + info['track_id'], kind='add', scope='frame', confidence='high' if info['distance'] < 1.5 else 'medium',
                                label=L(f'延续轨迹 {info["track_id"]}（插值补框）', f'Extend track {info["track_id"]} (interpolated box)'),
                                detail=L(f'轨迹在第 {near_before} / {near_after} 帧存在，插值位置距相机点簇 {info["distance"]:.1f} m。',
                                         f'The track exists in frames {near_before} / {near_after}; the interpolated position is {info["distance"]:.1f} m from the camera cluster.'),
                                preview=dict(box, id='suggest-extend'), after=self._compact_eval(frame.evaluate_box(dict(box, id='ext'))),
                                request=request('apply_suggestion', L(f'延续轨迹 {info["track_id"]}', f'Extend {info["track_id"]}'), changes=[dict(frame_index=i, ops=[dict(op='add', box=box)])])))
        options.append(dict(id='add-new', kind='add', scope='frame', confidence='medium' if row.get('candidate_group_hits', 0) >= 3 else 'low',
                            label=L(f'新建 {cls} 框（按可见点簇与类别先验尺寸）', f'New {cls} box (visible cluster + class size prior)'),
                            detail=L('朝向取点簇最小外接矩形并参考邻近同类框；被遮挡方向使用类别典型尺寸，请在三视图中确认。',
                                     'Heading from the min-area rectangle of the cluster and nearby boxes; occluded extents use the class size prior. Check it in the three-view.'),
                            preview=dict(proposal, id='suggest-new'), after=after,
                            request=request('add_box', L(f'新建 {cls} 框', f'Add {cls} box'), changes=[dict(frame_index=i, ops=[dict(op='add', box=proposal)])])))
        span = self._missing_span_option(sid, row, cls, proposal, pose)
        if span:
            options.insert(len(options) - 1, span)
        return options

    def _missing_span_option(self, sid, row, cls, proposal, pose) -> dict | None:
        """Keyframe boxes across a repeated missing group, joined by map-frame interpolation."""
        group = row.get('candidate_group_id')
        poses = self.poses(sid)
        if not group or poses is None or pose is None:
            return None
        conn = self._review(sid)
        if not conn:
            return None
        db, _ = conn
        try:
            members = db.execute("""SELECT frame_index,json_extract(payload,'$.matched_instance.id') FROM issues
                                    WHERE json_extract(payload,'$.candidate_group_id')=? ORDER BY frame_index""", (group,)).fetchall()
        finally:
            db.close()
        frames = sorted({f: inst for f, inst in members}.items())
        if len(frames) < 3:
            return None
        first, last = frames[0][0], frames[-1][0]
        # Keyframes roughly every 15 frames so a moving object can turn between them.
        picks = sorted({frames[k][0] for k in np.linspace(0, len(frames) - 1, min(len(frames), max(2, (last - first) // 15 + 2))).round().astype(int)})
        world = to_world(pose, proposal)
        tid = 'MAN-' + uuid4().hex[:8]; ops, good = [], 0
        for f in picks:
            inst_id = dict(frames)[f]
            frame, _ = self.review.frame_review(sid, f)
            inst = next((o for o in frame.objects if o['id'] == inst_id), None)
            if inst is None or len(inst['point_ids']) < 3:
                continue
            reference = from_world(poses[f], world['world_center'], world['world_rotation_xyzw'])['yaw']
            box = box_from_cluster(frame.points[inst['point_ids']], cls, reference)
            box.update(track_id=tid, id=f'{tid}-studio-{f:06d}')
            good += frame.evaluate_box(dict(box))['category'] == 'supported'
            ops.append(dict(frame_index=f, ops=[dict(op='add', box=box)]))
        if len(ops) < 2:
            return None
        keys = [c['frame_index'] for c in ops]
        return dict(id='add-span', kind='add', scope='track', confidence='medium' if good >= len(ops) / 2 else 'low',
                    label=L(f'补建整段轨迹：{len(keys)} 个关键帧 + 插值（帧 {first + 1}–{last + 1}）', f'Rebuild the span: {len(keys)} keyframes + interpolation (frames {first + 1}–{last + 1})'),
                    detail=L(f'在相机重复检出的关键帧按点簇拟合 {cls} 框（{good}/{len(keys)} 个经相机复核为支持），关键帧之间按地图坐标插值。应用后请抽查转弯处。',
                             f'Fits {cls} boxes to the camera cluster at keyframes ({good}/{len(keys)} camera-supported) and interpolates between them in map coordinates. Spot-check turns afterwards.'),
                    preview=next((dict(c['ops'][0]['box'], id='suggest-span') for c in ops if c['frame_index'] == row['frame_index']), dict(proposal, id='suggest-span')),
                    request=dict(kind='add_track', label=f'add {cls} track {first + 1}-{last + 1}', labels=L(f'补建 {cls} 轨迹 {first + 1}–{last + 1}', f'Add {cls} track {first + 1}–{last + 1}'), changes=ops,
                                 interpolate=[dict(track_id=tid, **{'from': a, 'to': b}) for a, b in zip(keys, keys[1:]) if b - a > 1]))

    def _track_extension(self, sid, i, cluster_center, cls, pose, present):
        index = self.index(sid); frames = index.ensure(); world = pose[:3, :3] @ cluster_center + pose[:3, 3]
        best = None
        candidates = {r['track_id'] for f in range(max(0, i - 12), min(len(frames), i + 13)) for r in frames[f] if r.get('track_id')} - present
        for tid in candidates:
            rows = [(f, r) for f, r in index.track_rows(tid) if abs(f - i) <= 12 and r.get('w') and r.get('q')]
            if not rows or family(rows[0][1]['class_name']) != family(cls):
                continue
            before = max(((f, r) for f, r in rows if f < i), default=None, key=lambda x: x[0])
            after = min(((f, r) for f, r in rows if f > i), default=None, key=lambda x: x[0])
            if before and after:
                t = (i - before[0]) / (after[0] - before[0]); w, q = interpolate_world(before[1], after[1], t); ref = before[1]
            else:
                ref = (before or after)[1]; w, q = np.asarray(ref['w']), ref['q']
            distance = float(np.linalg.norm(w[:2] - world[:2]))
            limit = 3.0 if family(cls) == 'vehicle' else 1.2
            if distance < limit and (best is None or distance < best[1]['distance']):
                local = from_world(pose, w, q)
                box = dict(class_name=ref['class_name'], track_id=tid, size=dict(zip('xyz', ref['s'])), **local)
                best = (box, dict(track_id=tid, distance=distance, before=before[0] if before else None, after=after[0] if after else None))
        return best

    def _suggest_lidar(self, sid, case_id: str) -> dict:
        case = next((c for c in self._lidar(sid) if c['id'] == case_id), None)
        if case is None:
            raise KeyError(case_id)
        tid = case['track_id']; options = []
        if case['rule'] in ('short_track', 'unsupported_fill'):
            frames = case['frames']
            label = L(f'删除 {tid} 在 {len(frames)} 帧中的框', f'Delete {tid} in {len(frames)} frame(s)')
            options.append(dict(id='delete-frames', kind='delete', scope='track', confidence='medium', label=label,
                                detail=L('这些框缺少LiDAR点支撑或只闪现几帧。', 'These boxes lack LiDAR support or only flicker for a few frames.'),
                                request=dict(kind='delete_track', label=label['en'], labels=label,
                                                                               track_ops=[dict(op='delete', track_id=tid, frames=frames)])))
        if case['rule'] == 'possible_fragment':
            target = case['merge_into']
            label = L(f'合并到 {target}', f'Merge into {target}')
            options.append(dict(id='merge', kind='track', scope='track', confidence='medium', label=label,
                                detail=L(f'把 {tid} 的全部框改用轨迹ID {target}，并在断开区间插值补框。', f'Relabel every box of {tid} as {target} and interpolate the gap.'),
                                request=dict(kind='merge_track', label=f'merge {tid} -> {target}', labels=L(f'{tid} 合并到 {target}', f'Merge {tid} into {target}'),
                                             track_ops=[dict(op='relabel', track_id=tid, new_track_id=target, interpolate_gap=True)])))
        if case['rule'] == 'heading_flip':
            n = len(case['frames'])
            label = L(f'把 {n} 帧的朝向转回 180°', f'Rotate {n} flipped frame(s) by 180°')
            options.append(dict(id='fix-heading', kind='geometry', scope='track', confidence='medium', label=label,
                                detail=L('少数朝向那一段的框旋转180°，保持中心与尺寸。', 'Rotates the minority-orientation boxes by 180°, keeping centre and size.'),
                                request=request('apply_suggestion', L(f'{tid} 朝向修正', f'Fix heading {tid}'), track_ops=[dict(op='flip_heading', track_id=tid, frames=case['frames'])])))
        if case['rule'] == 'class_flicker':
            info = self.index(sid).tracks().get(tid) or {}
            label = L(f'整条轨迹统一为 {case["class_name"]}', f'Use {case["class_name"]} for the whole track')
            options.append(dict(id='unify-class', kind='class', scope='track', confidence='medium', label=label,
                                detail=L('采用出现次数最多的类别；也可以在检查器中手动选择。', 'Uses the most frequent class; you can also pick one in the inspector.'),
                                request=dict(kind='apply_suggestion', label=label['en'], labels=label,
                                                                                     track_ops=[dict(op='set_class', track_id=tid, class_name=info.get('class_name') or case['class_name'])])))
        return dict(issue_id=case_id, frame_index=case['keyframe']['frame_index'], types=[case['rule']], before=None, options=options)

    # ---------------------------------------------------------------- edits
    def _edit_layer(self, sid) -> str:
        """Child version that receives edits: the camera-review version when it applies, else a ``<time>_edits`` version."""
        try:
            data, run, cfg, active = self.review.locate(sid)
        except (FileNotFoundError, ValueError):
            active = None
        if active and active.get('status') == 'complete':
            try:
                return self.review._ensure_edit_layer(sid, run, cfg)
            except ReviewConflict:
                pass
        current = self.store._active_layer(sid)
        if current and self.store.scene(sid).read_version(current).get('kind') == 'edits':
            return current
        layer = self.store.create_version(sid, 'edits', parent=current, method='annotation_studio')
        self.store.activate_tracking_run(sid, layer, dict(method='annotation_studio', automatic_changes=False), 0)
        return layer

    def _mark(self, box: dict, action_id: str, pose, geometry_changed: bool, world_frame: str | None = None) -> dict:
        box.update(source_model='manual', source_stage='manual', track_locked=True)
        box['tracking'] = dict(box.get('tracking') or {}, manual_reviewed=True, studio_action=action_id)
        box.pop('estimated', None); box.pop('needs_manual_adjustment', None)
        if geometry_changed:
            box['world_velocity'] = None
        if pose is not None:
            box.update(to_world(pose, box))
            if not box.get('world_frame'):
                box['world_frame'] = world_frame
        return box

    def _world_frame(self, sid) -> str | None:
        try:
            return self.registry.get(sid).adapter.get_tracking_pose_info(0).get('world_frame')
        except (ValueError, FileNotFoundError, AttributeError, IndexError):
            return None

    @staticmethod
    def _validate(box: dict) -> None:
        values = [*xyz(box['center']), *xyz(box['size']), box.get('yaw', 0), box.get('roll', 0), box.get('pitch', 0)]
        if not np.isfinite(np.asarray(values, dtype=float)).all():
            raise ValueError('Box values must be finite')
        if min(xyz(box['size'])) < 0.05 or max(xyz(box['size'])) > 60:
            raise ValueError('Box dimensions must be between 0.05 m and 60 m')
        if not str(box.get('class_name') or '').strip() or len(str(box['class_name'])) > 40:
            raise ValueError('A class name is required')

    def _expand_track_ops(self, sid, track_ops: list[dict]) -> dict[int, list[dict]]:
        """Translate track-level operations into per-frame box operations."""
        index = self.index(sid); out: dict[int, list[dict]] = {}
        poses = self.poses(sid) if any(op.get('op') == 'set_static' for op in track_ops) else None
        for op in track_ops:
            tid = op['track_id']; rows = index.track_rows(tid)
            if not rows:
                raise ValueError(f'Track {tid} has no boxes in the active layer')
            frames = set(op['frames']) if op.get('frames') else None
            if op.get('range'):
                lo, hi = op['range']; frames = {f for f, _ in rows if lo <= f <= hi}
            skip = set(op.get('skip_frames') or [])
            kind = op['op']
            if kind == 'set_static' and poses is None:
                raise ValueError('Pinning a static track needs full-SE3 poses')
            if kind == 'set_motion' and op.get('motion') not in MOTION_STATES:
                raise ValueError(f'Motion state must be one of {", ".join(MOTION_STATES)}')
            if kind == 'interpolate':
                out_rows = self._interpolate_ops(sid, tid, rows, int(op['from']), int(op['to']))
                for f, ops in out_rows.items():
                    out.setdefault(f, []).extend(ops)
                continue
            for f, row in rows:
                if (frames is not None and f not in frames) or f in skip:
                    continue
                if kind == 'delete':
                    item = dict(op='delete', id=row['id'])
                elif kind == 'set_class':
                    item = dict(op='update', id=row['id'], set=dict(class_name=op['class_name']), keep_geometry=True)
                elif kind == 'set_size':
                    item = dict(op='update', id=row['id'], set=dict(size=op['size']))
                elif kind == 'relabel':
                    item = dict(op='update', id=row['id'], set=dict(track_id=op['new_track_id']), keep_geometry=True)
                elif kind == 'flip_heading':
                    item = dict(op='update', id=row['id'], set=dict(yaw=wrap(row['r'][2] + math.pi)))
                elif kind == 'set_static':
                    # One map-frame pose for every frame: the object no longer moves or turns.
                    item = dict(op='update', id=row['id'], set=dict(from_world(poses[f], op['w'], op['q']), motion_state='static'), motion_manual=True)
                elif kind == 'set_motion':
                    item = dict(op='update', id=row['id'], set=dict(motion_state=op['motion']), keep_geometry=True, motion_manual=True)
                elif kind == 'accept':
                    item = dict(op='accept', id=row['id'])
                else:
                    raise ValueError(f'Unknown track operation {kind}')
                out.setdefault(f, []).append(item)
            if kind == 'set_static' and op.get('fill_frames'):
                # The pinned box also goes into the frames where the object is seen but has no box yet.
                have = {f for f, _ in rows}
                size = op.get('size') or dict(zip('xyz', np.median([r['s'] for _, r in rows], axis=0).tolist()))
                cls = op.get('class_name') or Counter(r['class_name'] for _, r in rows).most_common(1)[0][0]
                for f in sorted({int(x) for x in op['fill_frames']} - have - skip):
                    if not 0 <= f < len(poses):
                        raise ValueError('Frame index out of range')
                    box = dict(from_world(poses[f], op['w'], op['q']), size=size, class_name=cls, track_id=tid, id=f'{tid}-studio-{f:06d}', motion_state='static')
                    out.setdefault(f, []).append(dict(op='add', box=box, stage='static_fill', motion_manual=True))
            if kind == 'relabel' and op.get('interpolate_gap'):
                target = index.track_rows(op['new_track_id'])
                if target:
                    lo = max(f for f, _ in target if f < rows[0][0]) if any(f < rows[0][0] for f, _ in target) else None
                    if lo is not None and rows[0][0] - lo > 1:
                        merged = sorted(target + rows, key=lambda x: x[0])
                        for f, ops in self._interpolate_ops(sid, op['new_track_id'], merged, lo, rows[0][0], track_label=op['new_track_id']).items():
                            out.setdefault(f, []).extend(ops)
        return out

    def _interpolate_ops(self, sid, tid, rows, start, end, track_label=None) -> dict[int, list[dict]]:
        poses = self.poses(sid)
        if poses is None:
            raise ValueError('Interpolation needs full-SE3 poses')
        by_frame = {f: r for f, r in rows}
        a, b = by_frame.get(start), by_frame.get(end)
        if not a or not b or not a.get('w') or not b.get('w') or not a.get('q') or not b.get('q'):
            raise ValueError('Both keyframes must contain this track with map-frame poses')
        out = {}
        for f in range(start + 1, end):
            t = (f - start) / (end - start); w, q = interpolate_world(a, b, t); local = from_world(poses[f], w, q)
            size = dict(zip('xyz', ((1 - t) * np.asarray(a['s']) + t * np.asarray(b['s'])).tolist()))
            existing = by_frame.get(f)
            if existing and existing.get('manual'):
                continue
            fields = dict(local, size=size)
            if existing:
                out[f] = [dict(op='update', id=existing['id'], set=fields, stage='interpolated')]
            else:
                out[f] = [dict(op='add', box=dict(fields, class_name=a['class_name'], track_id=track_label or tid,
                                                  id=f'{track_label or tid}-studio-{f:06d}'), stage='interpolated')]
        return out

    def _apply_ops(self, payload: dict, ops: list[dict], action_id: str, pose, frame_index: int, world_frame: str | None = None) -> tuple[dict, list, list]:
        rows = [dict(b) for b in payload.get('annotations', [])]; by_id = {b['id']: n for n, b in enumerate(rows)}
        original = {b['id']: b for b in payload.get('annotations', [])}
        before, after, deleted = {}, {}, set()
        for op in ops:
            kind = op['op']
            if kind == 'add':
                box = dict(op['box']); box.setdefault('id', 'studio-' + uuid4().hex[:12])
                box['class_name'] = annotation_class(box.get('class_name'))
                if box.get('track_id') and any(b.get('track_id') == box['track_id'] for b in rows):
                    raise ValueError(f'Frame {frame_index + 1} already contains track {box["track_id"]}; edit that box instead')
                if box['id'] in by_id:
                    raise ValueError(f'Box id {box["id"]} already exists')
                box.setdefault('track_id', 'MAN-' + uuid4().hex[:8]); box.setdefault('score', 1.0); box.setdefault('coord_frame', 'lidar')
                for k in ('roll', 'pitch', 'yaw'):
                    box[k] = float(box.get(k) or 0.0)
                self._validate(box); self._mark(box, action_id, pose, True, world_frame)
                if op.get('stage'):
                    box['source_stage'] = op['stage']; box['tracking']['origin'] = 'manual_' + op['stage']
                if op.get('motion_manual'):
                    box['tracking']['motion_source'] = 'manual'
                rows.append(box); by_id[box['id']] = len(rows) - 1; after[box['id']] = box
                continue
            n = by_id.get(op['id'])
            if n is None or op['id'] in deleted:
                raise StudioConflict(f'Box {op["id"]} no longer exists in frame {frame_index + 1}; refresh and retry')
            current = rows[n]
            if op.get('rev') and fingerprint(current) != op['rev']:
                raise StudioConflict(f'Box {op["id"]} changed since it was loaded (frame {frame_index + 1}); refresh before editing')
            if current['id'] in original:
                before.setdefault(current['id'], original[current['id']])
            if kind == 'delete':
                deleted.add(current['id']); after.pop(current['id'], None); continue
            updated = dict(current)
            if kind == 'accept':
                updated['tracking'] = dict(updated.get('tracking') or {}, review_status='manual_accepted', manual_reviewed=True, studio_action=action_id)
            elif kind == 'update':
                changes = {k: v for k, v in (op.get('set') or {}).items() if k in EDITABLE_FIELDS}
                if 'class_name' in changes:
                    changes['class_name'] = annotation_class(changes['class_name'])
                if 'motion_state' in changes and changes['motion_state'] not in MOTION_STATES:
                    raise ValueError(f'Motion state must be one of {", ".join(MOTION_STATES)}')
                for k in ('yaw', 'roll', 'pitch'):
                    if k in changes:
                        changes[k] = float(changes[k])
                geometry = any(k in changes for k in ('center', 'size', 'yaw', 'roll', 'pitch'))
                updated.update(changes); self._validate(updated); self._mark(updated, action_id, pose, geometry and not op.get('keep_geometry'), world_frame)
                if op.get('motion_manual'):
                    updated['tracking']['motion_source'] = 'manual'
                if op.get('stage'):
                    updated['source_stage'] = op['stage']; updated['tracking']['origin'] = 'manual_' + op['stage']
            else:
                raise ValueError(f'Unknown operation {kind}')
            rows[n] = updated; after[current['id']] = updated
        rows = [b for b in rows if b['id'] not in deleted]
        return dict(payload, annotations=rows), list(before.values()), list(after.values())

    def edit(self, sid, request: dict) -> dict:
        changes = {int(c['frame_index']): list(c.get('ops') or []) for c in request.get('changes') or []}
        with self.lock, self.review.lock:
            for f, ops in self._expand_track_ops(sid, request.get('track_ops') or []).items():
                changes.setdefault(f, []).extend(ops)
            decision = request.get('decision') or ('ignored' if request.get('kind') == 'ignore' else 'accepted' if request.get('kind') == 'accept' else 'resolved')
            if not changes and not request.get('issue_ids') and not request.get('case_ids') and not request.get('interpolate'):
                raise ValueError('Nothing to apply')
            total = self.registry.get_summary(sid).total_frames
            if any(not 0 <= f < total for f in changes):
                raise ValueError('Frame index out of range')
            action_id = uuid4().hex; poses = self.poses(sid); world_frame = self._world_frame(sid); records = []
            for f in sorted(changes):
                if not changes[f]:
                    continue
                payload = self.store._read_frame_payload(sid, f) or dict(frame_index=f, annotations=[], annotations_2d=[], meta={})
                new_payload, before, after = self._apply_ops(payload, changes[f], action_id, None if poses is None else poses[f], f, world_frame)
                records.append(dict(frame_index=f, before=before, after=after, payload=new_payload))
            issue_ids = list(dict.fromkeys(request.get('issue_ids') or []))
            if request.get('resolve_tracks'):
                issue_ids += self._track_issue_ids(sid, request['resolve_tracks'])
            layer = self._edit_layer(sid) if records else self.store._active_layer(sid)
            previous = self._decisions_snapshot(sid, issue_ids, request.get('case_ids') or [])
            labels = request.get('labels') if isinstance(request.get('labels'), dict) else None
            label = str(request.get('label') or (labels or {}).get('en') or request.get('kind') or 'edit')[:200]
            record = dict(id=action_id, created=now(), kind=request.get('kind') or 'edit', label=label, labels=labels, layer=layer, decision=decision,
                          issue_ids=issue_ids, case_ids=request.get('case_ids') or [], previous_decisions=previous, note=str(request.get('note') or '')[:1000],
                          changes=[{k: v for k, v in r.items() if k != 'payload'} for r in records])
            frames = [r['frame_index'] for r in records]
            db = self._history_db(sid)
            try:
                db.execute('INSERT INTO actions VALUES(?,?,?,?,?,?,?)', (action_id, record['created'], record['kind'], label, 'applying', json.dumps(frames), json.dumps(record)))
                db.commit()
                for r in records:
                    self.review._write_frame(sid, r['frame_index'], r['payload'])
                # Second phase: interpolation between keyframes that this action just wrote.
                if request.get('interpolate'):
                    later = []
                    for item in request['interpolate']:
                        rows = self.index(sid).track_rows(item['track_id'])
                        for f, ops in sorted(self._interpolate_ops(sid, item['track_id'], rows, int(item['from']), int(item['to'])).items()):
                            payload = self.store._read_frame_payload(sid, f) or dict(frame_index=f, annotations=[], annotations_2d=[], meta={})
                            new_payload, before, after = self._apply_ops(payload, ops, action_id, None if poses is None else poses[f], f, world_frame)
                            self.review._write_frame(sid, f, new_payload); later.append(dict(frame_index=f, before=before, after=after))
                    if later:
                        if not records:
                            record['layer'] = layer = self._edit_layer(sid)
                        record['changes'] += later; frames = sorted({*frames, *(c['frame_index'] for c in later)})
                        db.execute('UPDATE actions SET frames=?,payload=? WHERE id=?', (json.dumps(frames), json.dumps(record), action_id)); db.commit()
                self._set_decisions(sid, issue_ids, record['case_ids'], decision, action_id, record['note'])
                db.execute("UPDATE actions SET status='done' WHERE id=?", (action_id,)); db.commit()
            finally:
                db.close()
            save(self.store.scene(sid).actions / f'{action_id}.json', dict(record, status='done'))
            return dict(action_id=action_id, frames=frames, layer=layer, decision=decision, issues=len(issue_ids),
                        boxes=sum(len(r['before']) + len(r['after']) for r in records))

    def _track_issue_ids(self, sid, track_ids) -> list[str]:
        conn = self._review(sid)
        if not conn:
            return []
        db, _ = conn
        try:
            marks = ','.join('?' * len(track_ids))
            return [r[0] for r in db.execute(f'SELECT id FROM issues WHERE track_id IN ({marks})', list(track_ids))]
        finally:
            db.close()

    def _decisions_snapshot(self, sid, issue_ids, case_ids) -> dict:
        snap = dict(issues={}, cases={})
        conn = self._review(sid) if issue_ids else None
        if conn:
            db, _ = conn
            try:
                for iid in issue_ids:
                    r = db.execute('SELECT * FROM manual.decisions WHERE issue_id=?', (iid,)).fetchone()
                    snap['issues'][iid] = dict(r) if r else None
            finally:
                db.close()
        if case_ids:
            db = self._history_db(sid)
            try:
                for cid in case_ids:
                    r = db.execute('SELECT * FROM case_decisions WHERE case_id=?', (cid,)).fetchone()
                    snap['cases'][cid] = dict(r) if r else None
            finally:
                db.close()
        return snap

    def _set_decisions(self, sid, issue_ids, case_ids, status, action_id, note=''):
        try:
            self._write_decisions(sid, issue_ids, case_ids, status, action_id, note)
        finally:
            self._forget_review(sid)

    def _write_decisions(self, sid, issue_ids, case_ids, status, action_id, note=''):
        conn = self._review(sid) if issue_ids else None
        if conn:
            db, _ = conn
            try:
                for iid in issue_ids:
                    db.execute('INSERT OR REPLACE INTO manual.decisions VALUES(?,?,?,?)', (iid, status, 'studio:' + action_id, note))
                db.commit()
            finally:
                db.close()
        if case_ids:
            db = self._history_db(sid)
            try:
                for cid in case_ids:
                    db.execute('INSERT OR REPLACE INTO case_decisions VALUES(?,?,?,?)', (cid, status, action_id, note))
                db.commit()
            finally:
                db.close()

    def _restore_decisions(self, sid, record: dict, owner: str):
        try:
            self._write_restored(sid, record, owner)
        finally:
            self._forget_review(sid)

    def _write_restored(self, sid, record: dict, owner: str):
        prev = record.get('previous_decisions') or {}
        conn = self._review(sid) if prev.get('issues') else None
        if conn:
            db, _ = conn
            try:
                for iid, row in prev['issues'].items():
                    current = db.execute('SELECT last_action_id FROM manual.decisions WHERE issue_id=?', (iid,)).fetchone()
                    if current is None or current[0] != 'studio:' + owner:
                        continue
                    if row:
                        db.execute('INSERT OR REPLACE INTO manual.decisions VALUES(?,?,?,?)', (iid, row['status'], row['last_action_id'], row['note']))
                    else:
                        db.execute('DELETE FROM manual.decisions WHERE issue_id=?', (iid,))
                db.commit()
            finally:
                db.close()
        if prev.get('cases'):
            db = self._history_db(sid)
            try:
                for cid, row in prev['cases'].items():
                    current = db.execute('SELECT action_id FROM case_decisions WHERE case_id=?', (cid,)).fetchone()
                    if current is None or current[0] != owner:
                        continue
                    if row:
                        db.execute('INSERT OR REPLACE INTO case_decisions VALUES(?,?,?,?)', (cid, row['status'], row['action_id'], row['note']))
                    else:
                        db.execute('DELETE FROM case_decisions WHERE case_id=?', (cid,))
                db.commit()
            finally:
                db.close()

    def _swap(self, sid, record: dict, undo: bool) -> None:
        """Replace ``after`` with ``before`` (undo) or the reverse, refusing on newer edits."""
        plans = []
        for change in record['changes']:
            source, target = (change['after'], change['before']) if undo else (change['before'], change['after'])
            payload = self.store._read_frame_payload(sid, change['frame_index']) or dict(annotations=[])
            current = {b['id']: b for b in payload.get('annotations', [])}
            for b in source:
                if b['id'] not in current or fingerprint(current[b['id']]) != fingerprint(b):
                    raise StudioConflict(f'Frame {change["frame_index"] + 1}: box {b["id"]} was edited later; undo the newer action first')
            vanished = {b['id'] for b in target} - {b['id'] for b in source}
            if vanished & set(current):
                raise StudioConflict(f'Frame {change["frame_index"] + 1}: a box with the same id exists again; undo the newer action first')
            replace = {b['id']: b for b in target}; remove = {b['id'] for b in source}
            rows = [replace.pop(b['id']) if b['id'] in replace else b for b in payload.get('annotations', []) if b['id'] not in remove or b['id'] in replace]
            rows.extend(replace.values())
            plans.append((change['frame_index'], dict(payload, annotations=rows)))
        for f, payload in plans:
            self.review._write_frame(sid, f, payload)

    def undo(self, sid, action_id: str) -> dict:
        with self.lock, self.review.lock:
            db = self._history_db(sid)
            try:
                row = db.execute('SELECT status,payload FROM actions WHERE id=?', (action_id,)).fetchone()
                if row is None:
                    raise KeyError(action_id)
                if row[0] == 'undone':
                    raise StudioConflict('Action already undone')
                record = json.loads(row[1]); self._swap(sid, record, undo=True); self._restore_decisions(sid, record, action_id)
                db.execute("UPDATE actions SET status='undone' WHERE id=?", (action_id,)); db.commit()
            finally:
                db.close()
            return dict(action_id=action_id, status='undone', frames=[c['frame_index'] for c in record['changes']])

    def redo(self, sid, action_id: str) -> dict:
        with self.lock, self.review.lock:
            db = self._history_db(sid)
            try:
                row = db.execute('SELECT status,payload FROM actions WHERE id=?', (action_id,)).fetchone()
                if row is None:
                    raise KeyError(action_id)
                if row[0] != 'undone':
                    raise StudioConflict('Only undone actions can be redone')
                record = json.loads(row[1]); self._swap(sid, record, undo=False)
                self._set_decisions(sid, record['issue_ids'], record['case_ids'], record['decision'], action_id, record.get('note', ''))
                db.execute("UPDATE actions SET status='done' WHERE id=?", (action_id,)); db.commit()
            finally:
                db.close()
            return dict(action_id=action_id, status='done', frames=[c['frame_index'] for c in record['changes']])

    def history(self, sid, limit=200) -> list[dict]:
        db = self._history_db(sid)
        try:
            rows = db.execute('SELECT id,created,kind,label,status,frames,payload FROM actions ORDER BY created DESC LIMIT ?', (limit,)).fetchall()
        finally:
            db.close()
        out = []
        for r in rows:
            frames = json.loads(r['frames']); payload = json.loads(r['payload'])
            out.append(dict(id=r['id'], source='studio', created=r['created'], kind=r['kind'], label=r['label'], labels=payload.get('labels'), status=r['status'], frames=frames,
                            boxes=sum(len(c['before']) + len(c['after']) for c in payload['changes']), issues=len(payload.get('issue_ids') or []),
                            decision=payload.get('decision')))
        try:
            # Camera-review actions belong to the layer that review analysed.
            reviewed = self._review_bound(sid, self.review.locate(sid)[2])
            for a in self.review.history(sid) if reviewed else []:
                out.append(dict(id=a['id'], source='review', created=a['created'], kind=a['kind'], label=f'Camera Review · {a["kind"]}', status=a['status'], frames=[], boxes=None, issues=None))
        except (FileNotFoundError, ValueError):
            pass
        out.sort(key=lambda a: a['created'], reverse=True)
        return out

    def action(self, sid, action_id: str) -> dict:
        db = self._history_db(sid)
        try:
            row = db.execute('SELECT status,payload FROM actions WHERE id=?', (action_id,)).fetchone()
        finally:
            db.close()
        if row is None:
            raise KeyError(action_id)
        return dict(json.loads(row[1]), status=row[0])

    # ------------------------------------------------------------ detection
    async def detect(self, sid, frame_index: int, model_profile_id: str, score_threshold: float = 0.3) -> dict:
        import httpx
        state = self.registry.get(sid); summary = state.adapter.get_frame_summary(frame_index)
        body = dict(model_profile_id=model_profile_id, model_name=model_profile_id, class_names=state.config.class_names,
                    items=[dict(frame_index=frame_index, pointcloud_path=state.adapter.get_inference_pointcloud_path(frame_index),
                                organized_pointcloud_path=summary.get('lidar_path'))])
        async with httpx.AsyncClient(base_url=self.worker_url, timeout=httpx.Timeout(600.0, connect=10.0)) as client:
            response = await client.post('/infer/openpcdet', json=body)
        if response.status_code >= 400:
            raise ValueError(response.text[:500])
        boxes = response.json()['results'][0]['annotations']
        kept = []
        for n, b in enumerate(boxes):
            if (b.get('score') or 0) < score_threshold:
                continue
            kept.append(dict(b, id=f'proposal-{frame_index}-{n}', class_name=annotation_class(b.get('class_name')), proposal_model=model_profile_id))
        return dict(frame_index=frame_index, model_profile_id=model_profile_id, score_threshold=score_threshold, boxes=kept)
