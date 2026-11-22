"""In-memory index of the active annotation layer for Annotation Studio.

Reading every frame JSON over a Windows bind mount takes ~10 s, so complete
(immutable) layers are cached on disk as compact rows. Sparse editable child
layers are re-read on start and refreshed through store write notifications.
"""
from __future__ import annotations

import gzip
import json
import math
import threading
from collections import Counter
from pathlib import Path

from scipy.spatial.transform import Rotation

CACHE_VERSION = 2
FILL_ORIGINS = {'gap_fill', 'backfill', 'forward_fill'}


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
        pts=support.get('points'),
    )


def world_yaw(row: dict) -> float | None:
    if not row.get('q'):
        return None
    return float(Rotation.from_quat(row['q']).as_euler('xyz')[2])


class LayerIndex:
    def __init__(self, store, total_frames: int, sid: str):
        self.store = store; self.sid = sid; self.total = total_frames
        self.lock = threading.RLock(); self.frames: list[list[dict]] | None = None; self.source: list[str | None] = []
        self.dirty: set[int] = set(); self._tracks = None; self.generation = 0

    # ------------------------------------------------------------------ build
    def _layers(self) -> list[str | None]:
        chain, layer, seen = [], self.store._active_layer(self.sid), set()
        while layer and layer not in seen:
            seen.add(layer); chain.append(layer)
            manifest = self._root() / 'tracking_runs' / layer / 'run.json'
            layer = json.loads(manifest.read_text()).get('parent_layer') if manifest.is_file() else None
        return chain + [None]

    def _root(self) -> Path:
        return self.store._sequence_root(self.sid)

    def _dir(self, layer: str | None) -> Path:
        return self._root() / 'tracking_runs' / layer / 'frames' if layer else self._root() / 'frames'

    def _cache_path(self, layer: str) -> Path:
        return self.store.root.parent / 'cache' / 'studio' / self.sid / f'{layer}.json.gz'

    @staticmethod
    def _read(path: Path) -> list[dict]:
        return [compact(b) for b in json.loads(path.read_text(encoding='utf-8')).get('annotations', [])]

    def _load_layer(self, layer: str | None, indices: set[int]) -> dict[int, list[dict]]:
        complete = False
        if layer:
            manifest = self._root() / 'tracking_runs' / layer / 'run.json'
            info = json.loads(manifest.read_text()) if manifest.is_file() else {}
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
                for i in sorted(self.dirty):
                    path = self.store._frame_path(self.sid, i)
                    self.frames[i] = self._read(path) if path.is_file() else []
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
                    t = tracks.setdefault(tid, dict(track_id=tid, classes=Counter(), frames=[], stages=Counter(), manual=0, accepted=0, motion=Counter()))
                    t['classes'][row['class_name']] += 1; t['frames'].append(i); t['stages'][row.get('origin') or row.get('stage') or 'unknown'] += 1
                    t['manual'] += row['manual']; t['accepted'] += row['accepted']; t['motion'][row.get('motion') or 'unknown'] += 1
            for t in tracks.values():
                t['class_name'] = t['classes'].most_common(1)[0][0]; t['first'] = t['frames'][0]; t['last'] = t['frames'][-1]; t['count'] = len(t['frames'])
                t['class_flicker'] = len(t['classes']) > 1; t['motion_state'] = t['motion'].most_common(1)[0][0]
                t['classes'] = dict(t['classes']); t['stages'] = dict(t['stages']); t.pop('motion')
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
