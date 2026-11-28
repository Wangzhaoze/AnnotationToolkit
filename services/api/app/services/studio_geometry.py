"""Box geometry helpers for Annotation Studio suggestions.

Everything here is deterministic geometry on LiDAR returns. A "suggestion" is a
proposal for a human to inspect, never an automatic label change.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

# Typical full-object dimensions (length, width, height) used when only one
# face of an object is visible. Values are conservative KITTI/nuScenes medians.
CLASS_PRIORS = {
    'car': (4.4, 1.85, 1.6), 'van': (5.2, 2.05, 2.3), 'truck': (8.0, 2.5, 3.2), 'bus': (11.5, 2.6, 3.2),
    'pedestrian': (0.7, 0.7, 1.75), 'bicycle': (1.8, 0.65, 1.65), 'motorcycle': (2.1, 0.8, 1.6),
}
FAMILY = {'car': 'vehicle', 'van': 'vehicle', 'truck': 'vehicle', 'bus': 'vehicle', 'pedestrian': 'person', 'bicycle': 'cycle', 'motorcycle': 'cycle'}


def annotation_class(name: str | None) -> str:
    """Map camera/detector vocabularies onto the annotation vocabulary."""
    key = str(name or '').strip().lower()
    return {'vehicle': 'car', 'person': 'pedestrian', 'cyclist': 'bicycle', 'motorbike': 'motorcycle'}.get(key, key)


def xyz(v) -> np.ndarray:
    return np.array([v['x'], v['y'], v['z']], dtype=float) if isinstance(v, dict) else np.asarray(v, dtype=float)


def vec(v) -> dict:
    return {'x': float(v[0]), 'y': float(v[1]), 'z': float(v[2])}


def rotation(box: dict) -> np.ndarray:
    return Rotation.from_euler('xyz', [box.get('roll', 0) or 0, box.get('pitch', 0) or 0, box.get('yaw', 0) or 0]).as_matrix()


def wrap(angle: float) -> float:
    return float((angle + math.pi) % (2 * math.pi) - math.pi)


def corners(box: dict) -> np.ndarray:
    """The 8 corners of a box (8 x 3) in its own (LiDAR) frame."""
    signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], dtype=float)
    return (signs * xyz(box['size']) / 2) @ rotation(box).T + xyz(box['center'])


def in_front(box: dict) -> bool:
    """Annotated only ahead of the sensor (+x): a box is left out once all 8 corners are behind it."""
    return bool((corners(box)[:, 0] > 0).any())


def points_in_box(points: np.ndarray, box: dict, margin: float = 0.0) -> np.ndarray:
    local = (points[:, :3] - xyz(box['center'])) @ rotation(box)
    return np.all(np.abs(local) <= xyz(box['size']) / 2 + margin, axis=1)


def fit_to_points(box: dict, points: np.ndarray, size_policy: str = 'grow', pad: float = 0.1) -> dict:
    """Refit ``box`` to ``points`` keeping its orientation.

    size_policy: ``keep`` (move only), ``grow`` (never shrink) or ``tight``.
    When the returns only span part of an axis (one visible face), the box is
    anchored to the face that faces the sensor instead of being centred on the
    partial point cluster.
    """
    pts = np.asarray(points, dtype=float)[:, :3]
    if len(pts) < 3:
        raise ValueError('At least three LiDAR returns are needed to refit a box')
    R = rotation(box); center = xyz(box['center']); size = xyz(box['size'])
    local = (pts - center) @ R
    lo = np.quantile(local, 0.03, axis=0); hi = np.quantile(local, 0.97, axis=0)
    sensor = (-center) @ R
    new_center = np.zeros(3); new_size = size.copy()
    for axis in range(2):
        span = hi[axis] - lo[axis] + pad
        if size_policy == 'grow':
            new_size[axis] = max(size[axis], span)
        elif size_policy == 'tight' and span >= 0.6 * size[axis]:
            new_size[axis] = span
        if span >= new_size[axis] - 1e-6:
            new_center[axis] = (lo[axis] + hi[axis]) / 2
        elif sensor[axis] < lo[axis]:
            new_center[axis] = lo[axis] - pad / 2 + new_size[axis] / 2
        elif sensor[axis] > hi[axis]:
            new_center[axis] = hi[axis] + pad / 2 - new_size[axis] / 2
        else:
            new_center[axis] = (lo[axis] + hi[axis]) / 2
    bottom = -size[2] / 2; top = size[2] / 2
    if size_policy == 'grow':
        bottom = min(bottom, lo[2] - pad / 2); top = max(top, hi[2] + pad / 2)
    elif size_policy == 'tight' and hi[2] - lo[2] + pad >= 0.6 * size[2]:
        bottom = lo[2] - pad / 2; top = hi[2] + pad / 2
    new_center[2] = (bottom + top) / 2; new_size[2] = top - bottom
    out = dict(box)
    out.update(center=vec(center + R @ new_center), size=vec(new_size))
    return out


def estimate_yaw(points: np.ndarray, reference_yaw: float | None = None) -> float:
    """Minimum-area BEV rectangle orientation, disambiguated by a reference heading."""
    xy = np.asarray(points, dtype=float)[:, :2]
    xy = xy - xy.mean(axis=0)
    best = (math.inf, 0.0)
    for angle in np.radians(np.arange(0, 90, 1.5)):
        c, s = math.cos(angle), math.sin(angle)
        rotated = xy @ np.array([[c, -s], [s, c]])
        span = np.quantile(rotated, 0.97, axis=0) - np.quantile(rotated, 0.03, axis=0)
        area = span[0] * span[1]
        if area < best[0]:
            best = (area, angle if span[0] >= span[1] else angle + math.pi / 2)
    # The long axis is only known modulo 180 degrees; pick the heading closest
    # to a neighbouring track (or the ego direction when there is none).
    reference = 0.0 if reference_yaw is None else reference_yaw
    return wrap(min((best[1], best[1] + math.pi), key=lambda a: abs(wrap(a - reference))))


def box_from_cluster(points: np.ndarray, class_name: str, reference_yaw: float | None = None) -> dict:
    """Full-size box hypothesis from a partially visible cluster."""
    cls = annotation_class(class_name)
    pts = np.asarray(points, dtype=float)[:, :3]
    yaw = estimate_yaw(pts, reference_yaw) if len(pts) >= 5 and cls in FAMILY and FAMILY[cls] != 'person' else (reference_yaw or 0.0)
    prior = np.array(CLASS_PRIORS.get(cls, (1.0, 1.0, 1.5)))
    seed = dict(class_name=cls, center=vec(np.median(pts, axis=0)), size=vec(np.full(3, 0.2)), yaw=yaw, roll=0.0, pitch=0.0)
    grown = fit_to_points(seed, pts, 'grow')
    size = np.maximum(xyz(grown['size']), prior * np.array([1.0, 1.0, 0.9]))
    seed.update(size=vec(size))
    return fit_to_points(seed, pts, 'keep')


def world_quaternion(pose: np.ndarray, box: dict) -> list[float]:
    return Rotation.from_matrix(np.asarray(pose)[:3, :3] @ rotation(box)).as_quat().tolist()


def to_world(pose: np.ndarray, box: dict) -> dict:
    pose = np.asarray(pose, dtype=float)
    return dict(world_center=vec(pose[:3, :3] @ xyz(box['center']) + pose[:3, 3]), world_rotation_xyzw=world_quaternion(pose, box))


def from_world(pose: np.ndarray, world_center, quaternion) -> dict:
    """LiDAR-frame centre and roll/pitch/yaw from a map-frame pose."""
    pose = np.asarray(pose, dtype=float)
    inv_r = pose[:3, :3].T
    center = inv_r @ (xyz(world_center) - pose[:3, 3])
    roll, pitch, yaw = Rotation.from_matrix(inv_r @ Rotation.from_quat(quaternion).as_matrix()).as_euler('xyz')
    return dict(center=vec(center), roll=float(roll), pitch=float(pitch), yaw=float(yaw))


def interpolate_world(a: dict, b: dict, t: float) -> tuple[np.ndarray, list[float]]:
    """Linear map-frame centre and slerped orientation between two observations."""
    center = (1 - t) * xyz(a['w']) + t * xyz(b['w'])
    slerp = Slerp([0, 1], Rotation.from_quat([a['q'], b['q']]))
    return center, slerp([t]).as_quat()[0].tolist()
