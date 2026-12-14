"""In-memory index of the active annotation version for Annotation Studio.

Reading every frame JSON over a Windows bind mount takes ~10 s, so complete
(immutable) versions are cached as compact rows in ``cache/<scene>/studio_index/``.
Sparse editable child versions are re-read on start and refreshed through store
write notifications.
"""
from __future__ import annotations

import gzip
import json
import math
import threading
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

CACHE_VERSION = 3
FILL_ORIGINS = {'gap_fill', 'backfill', 'forward_fill', 'static_fill'}
# Motion from the map positions of a track: 90th-percentile distance from its median
# position. Below the first value the object is static, above the second it moves;
# in between the tracker's own label decides.
MOTION_SPREAD = {'vehicle': (0.8, 2.0), 'other': (0.4, 1.0)}
# Largest plausible map displacement per frame (10 Hz) before a position jump is flagged.
MAX_STEP = {'vehicle': 4.0, 'other': 1.5}


def compact(box: dict) -> dict:
    tracking = box.get('tracking') or {}
    support = tracking.get('point_support') or {}
    center = box['center']; size = box['size']; world = box.get('world_center')
    return dict(
        id=box['id'], track_id=box.get('track_id'), class_name=box.get('class_name'), score=round(float(box.get('score') or 0), 4),
        c=[center['x'], center['y'], center['z']], s=[size['x'], size['y'], size['z']],
        r=[box.get('roll') or 0.0, box.get('pitch') or 0.0, box.get('yaw') or 0.0],
        w=[world['x'], world['y'], world['z']] if world else None, q=box.get('world_rotation_xyzw'),
        stage=box.get('source_stage'), origin=tracking.get('origin'), motion=box.get('motion_state'),
        manual=box.get('source_model') == 'manual', accepted=tracking.get('review_status') == 'manual_accepted',
        pts=support.get('points'), ms=tracking.get('motion_source'),
    )


def world_yaw(row: dict) -> float | None:
    if not row.get('q'):
        return None
    return float(Rotation.from_quat(row['q']).as_euler('xyz')[2])


def pin_pose(rows: list[dict]) -> tuple[np.ndarray, list[float]]:
    """One map pose (centre, quaternion) for a static object from its boxes' map poses ``w`` / ``q``:
    the median position and the orientation of the box closest to the heading most boxes face."""
    w = np.median(np.array([r['w'] for r in rows]), axis=0)
    yaws = np.array([world_yaw(r) for r in rows])
    # The axis is the doubled-angle mean; the side is the one most boxes face.
    axis = 0.5 * math.atan2(np.sin(2 * yaws).mean(), np.cos(2 * yaws).mean())
    facing = axis if np.cos(yaws - axis).sum() >= 0 else _wrap(axis + math.pi)
    medoid = min(rows, key=lambda r: abs(_wrap(world_yaw(r) - facing)) + 0.05 * float(np.linalg.norm(np.array(r['w']) - w)))
    return w, list(medoid['q'])


class LayerIndex:
    """Compact rows of every frame of a version and its parents (``top``; default: the active version)."""

    def __init__(self, store, total_frames: int, sid: str, top: str | None = None):
        self.store = store; self.sid = sid; self.total = total_frames; self.top = top
        self.lock = threading.RLock(); self.frames: list[list[dict]] | None = None; self.source: list[str | None] = []
        self.dirty: set[int] = set(); self._tracks = None; self.generation = 0

    # ------------------------------------------------------------------ build
    def _layers(self) -> list[str]:
        """The version chain, nearest first."""
        return self.store.scene(self.sid).chain(self.top or self.store._active_layer(self.sid))

    def _root(self) -> Path:
        return self.store._sequence_root(self.sid)

    def _dir(self, layer: str | None) -> Path:
        return self.store.scene(self.sid).frames_dir(layer) if layer else self._root() / 'frames'

    def _cache_path(self, layer: str) -> Path:
        return self.store.scene(self.sid).studio_index_cache / f'{layer}.json.gz'

    def _locate(self, frame_index: int, layers: list[str] | None = None) -> tuple[str | None, Path | None]:
        for layer in self._layers() if layers is None else layers:
            path = self._dir(layer) / f'{frame_index:06d}.json'
            if path.is_file():
                return layer, path
        return None, None

    @staticmethod
    def _read(path: Path) -> list[dict]:
        return [compact(b) for b in json.loads(path.read_text(encoding='utf-8')).get('annotations', [])]

    def _load_layer(self, layer: str | None, indices: set[int]) -> dict[int, list[dict]]:
        complete = False
        if layer:
            manifest = self.store.scene(self.sid).version_file(layer)
            info = json.loads(manifest.read_text(encoding='utf-8')) if manifest.is_file() else {}
            complete = info.get('status') == 'complete' and len(indices) >= self.total
            stamp = manifest.stat().st_mtime_ns if manifest.is_file() else 0
        if complete:
            cache = self._cache_path(layer)
            if cache.is_file():
                try:
                    payload = json.loads(gzip.decompress(cache.read_bytes()))
                    if payload.get('version') == CACHE_VERSION and payload.get('stamp') == stamp and payload.get('count') == len(indices):
                        return {int(k): v for k, v in payload['frames'].items()}
                except (OSError, ValueError):
                    pass
        frames = {i: self._read(self._dir(layer) / f'{i:06d}.json') for i in sorted(indices)}
        if complete:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temp = cache.with_suffix('.tmp')
            temp.write_bytes(gzip.compress(json.dumps(dict(version=CACHE_VERSION, stamp=stamp, count=len(indices), frames=frames)).encode()))
            temp.replace(cache)
        return frames

    def _build(self) -> None:
        frames: list[list[dict] | None] = [None] * self.total; source: list[str | None] = [None] * self.total
        for layer in self._layers():
            directory = self._dir(layer)
            if not directory.is_dir():
                continue
            present = {int(p.stem) for p in directory.glob('*.json') if p.stem.isdigit() and int(p.stem) < self.total}
            wanted = {i for i in present if frames[i] is None}
            if not wanted:
                continue
            loaded = self._load_layer(layer, present) if len(present) >= self.total else {i: self._read(directory / f'{i:06d}.json') for i in wanted}
            for i in wanted:
                frames[i] = loaded[i]; source[i] = layer
        self.frames = [f or [] for f in frames]; self.source = source; self.dirty.clear(); self._tracks = None; self.generation += 1

    def ensure(self) -> list[list[dict]]:
        with self.lock:
            if self.frames is None:
                self._build()
            if self.dirty:
                layers = self._layers()
                for i in sorted(self.dirty):
                    layer, path = self._locate(i, layers)
                    self.frames[i] = self._read(path) if path else []; self.source[i] = layer
                self.dirty.clear(); self._tracks = None; self.generation += 1
            return self.frames

    def invalidate(self, frame_index: int | None = None) -> None:
        with self.lock:
            if frame_index is None or self.frames is None:
                self.frames = None
            elif 0 <= frame_index < self.total:
                self.dirty.add(frame_index)

    # ------------------------------------------------------------- queries
    def tracks(self) -> dict[str, dict]:
        frames = self.ensure()
        with self.lock:
            if self._tracks is not None:
                return self._tracks
            tracks: dict[str, dict] = {}
            for i, rows in enumerate(frames):
                for row in rows:
                    tid = row.get('track_id')
                    if not tid:
                        continue
                    t = tracks.setdefault(tid, dict(track_id=tid, classes=Counter(), frames=[], stages=Counter(), manual=0, accepted=0, motion=Counter(),
                                                    set_motion=Counter(), tracked_motion=Counter(), positions=[]))
                    t['classes'][row['class_name']] += 1; t['frames'].append(i); t['stages'][row.get('origin') or row.get('stage') or 'unknown'] += 1
                    t['manual'] += row['manual']; t['accepted'] += row['accepted']; t['motion'][row.get('motion') or 'unknown'] += 1
                    if row.get('ms') == 'manual' and row.get('motion'):
                        t['set_motion'][row['motion']] += 1
                    elif row.get('ms') == 'tracking' and row.get('motion'):
                        t['tracked_motion'][row['motion']] += 1
                    if row.get('w'):
                        t['positions'].append(row['w'][:2])
            for t in tracks.values():
                t['class_name'] = t['classes'].most_common(1)[0][0]; t['first'] = t['frames'][0]; t['last'] = t['frames'][-1]; t['count'] = len(t['frames'])
                t['class_flicker'] = len(t['classes']) > 1; t['motion_state'] = t['motion'].most_common(1)[0][0]
                t['motion'], t['motion_source'], t['spread'] = _classify(t)
                t['classes'] = dict(t['classes']); t['stages'] = dict(t['stages']); t.pop('set_motion'); t.pop('tracked_motion'); t.pop('positions')
            self._tracks = tracks
            return tracks

    def track_rows(self, track_id: str) -> list[tuple[int, dict]]:
        frames = self.ensure(); track = self.tracks().get(track_id)
        if not track:
            return []
        return [(i, row) for i in sorted(set(track['frames'])) for row in frames[i] if row.get('track_id') == track_id]

    def lidar_checks(self) -> list[dict]:
        """LiDAR-only consistency checks; they also cover objects outside the camera view."""
        frames = self.ensure(); cases = []
        tracks = self.tracks()
        for tid, t in tracks.items():
            rows = self.track_rows(tid)
            if t['count'] <= 3 and not t['manual']:
                cases.append(dict(rule='short_track', track_id=tid, frames=[i for i, _ in rows], class_name=t['class_name'],
                                  detail=f'Track exists in only {t["count"]} frame(s); likely a detector flicker or fragment.'))
            unsupported = [i for i, r in rows if r.get('origin') in FILL_ORIGINS and r.get('pts') is not None and r['pts'] < 3
                           and math.hypot(r['c'][0], r['c'][1]) < 50 and not r['manual']]
            for run in _runs(unsupported):
                if len(run) >= 3:
                    cases.append(dict(rule='unsupported_fill', track_id=tid, frames=run, class_name=t['class_name'],
                                      detail=f'{len(run)} generated boxes have fewer than 3 LiDAR returns inside.'))
            # Each >115 degree jump between adjacent frames toggles the orientation;
            # the minority orientation is the one proposed for a 180 degree fix.
            parity, jumps, previous, sides = 0, 0, None, {0: [], 1: []}
            for i, r in rows:
                yaw = world_yaw(r)
                if yaw is None:
                    continue
                if previous is not None and i - previous[0] <= 2 and abs(_wrap(yaw - previous[1])) > 2.0:
                    parity ^= 1; jumps += 1
                sides[parity].append(i); previous = (i, yaw)
            if jumps and t['class_name'] not in ('pedestrian',):
                minority = sides[1] if len(sides[1]) <= len(sides[0]) else sides[0]
                cases.append(dict(rule='heading_flip', track_id=tid, frames=minority, jumps=jumps, class_name=t['class_name'],
                                  detail=f'{jumps} heading jump(s) above 115 degrees; {len(minority)} frame(s) point the other way.'))
            if t['class_flicker']:
                cases.append(dict(rule='class_flicker', track_id=tid, frames=sorted(set(t['frames'])), class_name=t['class_name'],
                                  detail='One track carries several classes: ' + ', '.join(f'{k} x{v}' for k, v in t['classes'].items())))
            cases.extend(_jumps(tid, t, rows))
            weak = [i for i, r in rows if r.get('origin') not in FILL_ORIGINS and r.get('pts') is not None and r['pts'] < 5
                    and math.hypot(r['c'][0], r['c'][1]) < 40 and not r['manual']]
            if len(weak) >= 2 or (weak and t['count'] <= 3):
                cases.append(dict(rule='weak_support', track_id=tid, frames=weak, class_name=t['class_name'],
                                  detail=f'{len(weak)} detected box(es) within 40 m hold fewer than 5 LiDAR returns; possibly a false detection.'))
        ends = sorted(((t['last'], tid) for tid, t in tracks.items()), key=lambda x: x[0])
        starts: dict[int, list[str]] = {}
        for tid, t in tracks.items():
            starts.setdefault(t['first'], []).append(tid)
        best: dict[str, tuple[float, str, int]] = {}
        for last, tid in ends:
            a = tracks[tid]; tail = self._row(frames, last, tid)
            if not tail or not tail.get('w'):
                continue
            for gap in range(1, 16):
                for other in starts.get(last + gap, []):
                    b = tracks[other]
                    if other == tid or _family(b['class_name']) != _family(a['class_name']):
                        continue
                    head = self._row(frames, b['first'], other)
                    distance = math.dist(tail['w'], head['w']) if head and head.get('w') else math.inf
                    if distance < 1.5 + 0.35 * gap and (other not in best or distance < best[other][0]):
                        best[other] = (distance, tid, gap)
        # One merge proposal per fragment: the closest predecessor.
        for other, (distance, tid, gap) in best.items():
            b = tracks[other]
            cases.append(dict(rule='possible_fragment', track_id=other, merge_into=tid, gap=gap, distance=round(distance, 2), frames=sorted(set(b['frames'])),
                              class_name=b['class_name'], detail=f'Starts {gap} frame(s) after {tid} ends, {distance:.1f} m away; may be the same object.'))
        # Duplicates: two tracks boxing the same object in the same frame.
        pairs: dict[tuple[str, str], list[int]] = {}
        for i, rows in enumerate(frames):
            boxed = [r for r in rows if r.get('track_id')]
            if len(boxed) < 2:
                continue
            xy = np.array([r['c'][:2] for r in boxed]); width = np.array([min(r['s'][0], r['s'][1]) for r in boxed])
            near = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1)) < np.maximum(0.6, 0.5 * np.minimum(width[:, None], width[None, :]))
            for a, b in zip(*np.nonzero(np.triu(near, 1))):
                ta, tb = boxed[a]['track_id'], boxed[b]['track_id']
                if ta != tb:
                    pairs.setdefault(tuple(sorted((ta, tb))), []).append(i)
        for (ta, tb), found in pairs.items():
            short, long = sorted((ta, tb), key=lambda x: (tracks[x]['count'], x))
            found = sorted(set(found))
            # Objects passing close by overlap for a frame or two; duplicates stay together.
            if len(found) < 3 and len(found) < tracks[short]['count']:
                continue
            cases.append(dict(rule='duplicate', track_id=short, merge_into=long, frames=sorted(set(found)), class_name=tracks[short]['class_name'],
                              detail=f'Boxes the same object as {long} in {len(set(found))} frame(s); one of the two is a duplicate.'))
        return cases

    @staticmethod
    def _row(frames, index, tid):
        return next((r for r in frames[index] if r.get('track_id') == tid), None)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _family(name: str) -> str:
    return {'car': 'vehicle', 'van': 'vehicle', 'truck': 'vehicle', 'bus': 'vehicle'}.get(str(name).lower(), str(name).lower())


def _runs(values: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    for v in values:
        if runs and v - runs[-1][-1] <= 2:
            runs[-1].append(v)
        else:
            runs.append([v])
    return runs


def _classify(t: dict) -> tuple[str, str, float]:
    """static / moving / uncertain: a motion set in the Studio wins, then the Studio tracking
    pipeline's (its static step links and checks whole objects), else the map positions decide."""
    spread = 0.0
    if len(t['positions']) >= 3:
        xy = np.asarray(t['positions'], dtype=float)
        spread = float(np.percentile(np.linalg.norm(xy - np.median(xy, axis=0), axis=1), 90))
    if t['set_motion']:
        label = t['set_motion'].most_common(1)[0][0]
        return ('static' if label == 'static' else 'moving'), 'manual', round(spread, 2)
    if t['tracked_motion']:
        label = t['tracked_motion'].most_common(1)[0][0]
        return ('static' if label == 'static' else 'moving' if label == 'dynamic' else 'uncertain'), 'auto', round(spread, 2)
    if len(t['positions']) < 3:
        return 'uncertain', 'auto', round(spread, 2)
    low, high = MOTION_SPREAD['vehicle' if _family(t['class_name']) == 'vehicle' else 'other']
    if spread <= low:
        return 'static', 'auto', round(spread, 2)
    if spread >= high:
        return 'moving', 'auto', round(spread, 2)
    label = t['motion'].most_common(1)[0][0]
    return ('static' if label == 'static' else 'moving' if label == 'dynamic' else 'uncertain'), 'auto', round(spread, 2)


def _jumps(tid: str, t: dict, rows: list[tuple[int, dict]]) -> list[dict]:
    """Sudden changes between neighbouring frames: heading (other than 180 degree flips), size, map position.

    Static objects are skipped: pinning gives them one pose in every frame.
    """
    if t['motion'] == 'static':
        return []
    family = _family(t['class_name'])
    yaw_limit = math.radians(30 if family == 'vehicle' else 45)
    step_limit = MAX_STEP['vehicle' if family == 'vehicle' else 'other']
    yaw, size, place = [], [], []
    previous = None
    for i, r in rows:
        # Two boxes of one track in the same frame are compared with the frame before, not each other.
        if previous is not None and 0 < i - previous[0] <= 2:
            j, p = previous
            if abs(r['s'][0] - p['s'][0]) > max(0.3, 0.15 * p['s'][0]) or abs(r['s'][1] - p['s'][1]) > max(0.25, 0.2 * p['s'][1]):
                size.append(i)
            a, b = world_yaw(p), world_yaw(r)
            if a is not None and b is not None and family != 'pedestrian' and yaw_limit < abs(_wrap(b - a)) < 2.0:
                yaw.append(i)
            if r.get('w') and p.get('w') and math.dist(r['w'][:2], p['w'][:2]) / (i - j) > step_limit:
                place.append(i)
        if previous is None or i != previous[0]:
            previous = (i, r)
    out = []
    if yaw:
        out.append(dict(rule='yaw_jump', track_id=tid, frames=yaw, class_name=t['class_name'],
                        detail=f'Heading changes by more than {round(math.degrees(yaw_limit))} degrees between neighbouring frames in {len(yaw)} frame(s).'))
    if size:
        out.append(dict(rule='size_jump', track_id=tid, frames=size, class_name=t['class_name'], detail=f'Box size jumps between neighbouring frames in {len(size)} frame(s).'))
    if place:
        out.append(dict(rule='position_jump', track_id=tid, frames=place, class_name=t['class_name'],
                        detail=f'Map position jumps more than {step_limit:g} m per frame in {len(place)} frame(s).'))
    return out
