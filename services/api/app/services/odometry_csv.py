"""Full-SE3 LiDAR odometry as a readable CSV plus a JSON sidecar.

``odometry_<UTC time>.csv``: one row per LiDAR frame,
``frame_index,timestamp_ns,x,y,z,qx,qy,qz,qw,review_required`` — the pose T_map_from_lidar
(position in metres, rotation as a unit quaternion). Floats are written with ``repr`` so a
pose read back is the same up to the quaternion round trip (~1e-15).
``odometry_<UTC time>.json``: world_frame, calibration_sha256, frames, source and statistics.

Only numpy is used, so the RaDelft odometry build script can import this file directly.
"""
from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path

import numpy as np

COLUMNS = ['frame_index', 'timestamp_ns', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'review_required']
PREFIX = 'odometry_'


def matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Unit quaternion (x, y, z, w) with w >= 0 of a 3x3 rotation matrix."""
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array([(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s])
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array([(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s])
    q /= np.linalg.norm(q)
    return -q if q[3] < 0 else q


def quaternion_to_matrix(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def to_csv(poses: np.ndarray, timestamps_ns, review_required) -> str:
    poses = np.asarray(poses, dtype=np.float64)
    out = io.StringIO(); writer = csv.writer(out, lineterminator='\n'); writer.writerow(COLUMNS)
    for i, (T, t, review) in enumerate(zip(poses, timestamps_ns, review_required)):
        q = matrix_to_quaternion(T[:3, :3])
        writer.writerow([i, int(t), *(repr(float(v)) for v in T[:3, 3]), *(repr(float(v)) for v in q), int(bool(review))])
    return out.getvalue()


def parse_csv(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(poses (N, 4, 4), timestamps_ns (N,) int64, review_required (N,) bool)."""
    reader = csv.DictReader(io.StringIO(text.lstrip('﻿')))
    if [c.strip() for c in reader.fieldnames or []] != COLUMNS:
        raise ValueError(f'Odometry CSV columns must be {",".join(COLUMNS)}')
    rows = list(reader)
    poses = np.tile(np.eye(4), (len(rows), 1, 1)); stamps = np.zeros(len(rows), dtype=np.int64); review = np.zeros(len(rows), dtype=bool)
    for k, row in enumerate(rows):
        if int(row['frame_index']) != k:
            raise ValueError(f'Odometry CSV row {k + 2}: frame_index {row["frame_index"]} out of order')
        stamps[k] = int(row['timestamp_ns'])
        poses[k, :3, 3] = [float(row[c]) for c in 'xyz']
        poses[k, :3, :3] = quaternion_to_matrix([float(row[c]) for c in ('qx', 'qy', 'qz', 'qw')])
        review[k] = row['review_required'].strip().lower() in ('1', 'true', 'yes')
    return poses, stamps, review


def write_odometry(directory: Path, stamp: str, poses, timestamps_ns, review_required, info: dict) -> tuple[Path, Path]:
    """Write ``odometry_<stamp>.csv`` and ``odometry_<stamp>.json`` (atomically)."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / f'{PREFIX}{stamp}.csv'; json_path = csv_path.with_suffix('.json')
    poses = np.asarray(poses, dtype=np.float64)
    meta = dict(info, frames=int(len(poses)), columns=COLUMNS, pose='T_map_from_lidar (position m, rotation quaternion x y z w)',
                review_required_frames=int(np.count_nonzero(review_required)))
    for path, text in ((csv_path, to_csv(poses, timestamps_ns, review_required)), (json_path, json.dumps(meta, indent=2, ensure_ascii=False))):
        temp = path.with_name(f'.{path.name}.tmp'); temp.write_text(text, encoding='utf-8', newline=''); os.replace(temp, path)
    return csv_path, json_path


def latest_odometry(directory: Path) -> Path | None:
    files = sorted(Path(directory).glob(f'{PREFIX}*.csv'))
    return files[-1] if files else None


def read_odometry(csv_path: Path) -> dict:
    """poses, timestamps_ns, review_required and the sidecar fields (world_frame, calibration_sha256 ...)."""
    csv_path = Path(csv_path); meta_path = csv_path.with_suffix('.json')
    if not meta_path.is_file():
        raise ValueError(f'Odometry {csv_path.name} has no {meta_path.name}')
    poses, stamps, review = parse_csv(csv_path.read_text(encoding='utf-8'))
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    return dict(meta, poses=poses, timestamps_ns=stamps, review_required=review, path=str(csv_path))
