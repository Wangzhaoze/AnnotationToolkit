"""Scene tracklist CSV: one file holds every box of one scene, one row per box.

Columns (UTF-8, comma separated, header row):

  scene          scene name (Scene6); checked on import when present
  frame_index    0-based frame of the scene
  timestamp      LiDAR time of the frame (unix s); checked on import when present
  track_id       one ID per object
  class          car, van, truck, bus, pedestrian, bicycle, motorcycle
  x, y, z        box centre in the LiDAR frame of that frame (m)
  length, width, height   box size (m), length along the heading
  yaw, pitch, roll        radians, LiDAR frame
  score          detector score (1 for boxes made by hand)
  motion         static, dynamic or uncertain
  motion_source  manual when the motion was set by hand, tracking when set by the tracking step, else empty
  source         detected, manual, static_fill (a static object's pinned box where it was not detected),
                 interpolated or predicted
  box_id         box ID (kept across export and import)

Import needs frame_index, track_id, class and x .. yaw; the other columns are optional.
"""
from __future__ import annotations

import csv
import io
import math

from app.services.studio_geometry import annotation_class

COLUMNS = ['scene', 'frame_index', 'timestamp', 'track_id', 'class', 'x', 'y', 'z', 'length', 'width', 'height',
           'yaw', 'pitch', 'roll', 'score', 'motion', 'motion_source', 'source', 'box_id']
REQUIRED = ['frame_index', 'track_id', 'class', 'x', 'y', 'z', 'length', 'width', 'height', 'yaw']
CLASSES = ('car', 'van', 'truck', 'bus', 'pedestrian', 'bicycle', 'motorcycle')
STAGES = ('detected', 'manual', 'static_fill', 'interpolated', 'predicted')
MOTION_SOURCES = ('manual', 'tracking')
MOTIONS = {'static': 'static', 'dynamic': 'dynamic', 'moving': 'dynamic', 'uncertain': 'uncertain', '': None}
# A CSV row belongs to the loaded scene only if its timestamp matches the frame's LiDAR time.
TIME_TOLERANCE_S = 0.05


def _num(value: float, digits: int) -> str:
    return f'{value:.{digits}f}'.rstrip('0').rstrip('.') if math.isfinite(value) else ''


def to_csv(scene: str, frames: list[list[dict]], timestamps: list[float]) -> str:
    """CSV of the compact index rows (``LayerIndex.ensure()``) of every frame."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(COLUMNS)
    for i, rows in enumerate(frames):
        for r in sorted(rows, key=lambda r: str(r.get('track_id') or '')):
            roll, pitch, yaw = r['r']
            source = 'manual' if r.get('manual') else (r.get('stage') or 'detected')
            writer.writerow([scene, i, f'{timestamps[i]:.6f}', r.get('track_id') or '', r.get('class_name') or '',
                             *(_num(v, 4) for v in r['c']), *(_num(v, 4) for v in r['s']),
                             _num(yaw, 6), _num(pitch, 6), _num(roll, 6), _num(float(r.get('score') or 0), 4),
                             r.get('motion') or '', r['ms'] if r.get('ms') in MOTION_SOURCES else '', source, r['id']])
    return out.getvalue()


def parse_csv(text: str, scene: str, timestamps: list[float]) -> tuple[list[list[dict]], dict]:
    """Boxes per frame (annotation-layer format, LiDAR frame) from a tracklist CSV.

    Raises ValueError naming the first problem (row numbers count the header as row 1).
    """
    reader = csv.DictReader(io.StringIO(text.lstrip('﻿')))
    header = [h.strip().lower() for h in reader.fieldnames or []]
    missing = [c for c in REQUIRED if c not in header]
    if missing:
        raise ValueError(f'CSV is missing column(s): {", ".join(missing)}')
    reader.fieldnames = header
    total = len(timestamps); frames: list[list[dict]] = [[] for _ in range(total)]
    seen: set[tuple[int, str]] = set(); ids: set[str] = set(); classes: dict[str, int] = {}; tracks: set[str] = set()
    for n, raw in enumerate(reader, start=2):
        row = {k: (v or '').strip() for k, v in raw.items() if k}
        if not any(row.values()):
            continue
        where = f'row {n}'
        if row.get('scene') and row['scene'] != scene:
            raise ValueError(f'{where}: scene {row["scene"]} is not the loaded scene {scene}')
        try:
            i = int(row['frame_index'])
            nums = {k: float(row[k]) for k in ('x', 'y', 'z', 'length', 'width', 'height', 'yaw')}
            nums.update({k: float(row[k]) if row.get(k) else 0.0 for k in ('pitch', 'roll')})
            score = float(row['score']) if row.get('score') else 1.0
        except ValueError as exc:
            raise ValueError(f'{where}: {exc}') from exc
        if not 0 <= i < total:
            raise ValueError(f'{where}: frame_index {i} is outside 0..{total - 1}')
        if row.get('timestamp') and abs(float(row['timestamp']) - timestamps[i]) > TIME_TOLERANCE_S:
            raise ValueError(f'{where}: timestamp {row["timestamp"]} does not match frame {i} of {scene} ({timestamps[i]:.6f})')
        if not all(math.isfinite(v) for v in nums.values()) or min(nums['length'], nums['width'], nums['height']) <= 0:
            raise ValueError(f'{where}: invalid geometry')
        tid = row['track_id']
        cls = annotation_class(row['class'])
        if not tid:
            raise ValueError(f'{where}: empty track_id')
        if cls not in CLASSES:
            raise ValueError(f'{where}: unknown class {row["class"]!r} (use {", ".join(CLASSES)})')
        if (i, tid) in seen:
            raise ValueError(f'{where}: track {tid} has two boxes in frame {i}')
        if row.get('motion', '').lower() not in MOTIONS:
            raise ValueError(f'{where}: unknown motion {row["motion"]!r}')
        seen.add((i, tid))
        stage = row.get('source', '').lower() or 'manual'
        if stage not in STAGES:
            raise ValueError(f'{where}: unknown source {row["source"]!r} (use {", ".join(STAGES)})')
        box_id = row.get('box_id') or f'{tid}-{i:06d}'
        if box_id in ids:
            box_id = f'{tid}-{i:06d}'
        ids.add(box_id)
        tracking = dict(origin='csv_import', review_status='automatic_unreviewed')
        if row.get('motion_source', '').lower() in MOTION_SOURCES:
            tracking['motion_source'] = row['motion_source'].lower()
        frames[i].append(dict(
            id=box_id, class_name=cls, score=score, track_id=tid, coord_frame='lidar',
            center=dict(x=nums['x'], y=nums['y'], z=nums['z']), size=dict(x=nums['length'], y=nums['width'], z=nums['height']),
            yaw=nums['yaw'], pitch=nums['pitch'], roll=nums['roll'], motion_state=MOTIONS[row.get('motion', '').lower()],
            source_stage=stage, source_model='manual' if stage == 'manual' else 'csv_import', track_locked=stage == 'manual', tracking=tracking))
        classes[cls] = classes.get(cls, 0) + 1; tracks.add(tid)
    boxes = sum(map(len, frames))
    if not boxes:
        raise ValueError('CSV has no boxes')
    return frames, dict(boxes=boxes, tracks=len(tracks), classes=classes)
