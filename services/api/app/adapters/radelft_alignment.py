"""RaDelft v4 static calibration and the separately estimated organized scan timing.

Ported from ADDataViewer's verified RaDelft adapter. Coordinates remain native
LiDAR (x forward, y left, z up), referenced to the LiDAR header timestamp.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def timestamp_ns(path: Path) -> int:
    seconds, fraction = path.stem.split('.', 1)
    return int(seconds) * 1_000_000_000 + int(fraction.ljust(9, '0')[:9])


def motion_points(points: np.ndarray, motion: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    """Apply exp(fraction * log(motion)) to each point, including SE3 translation."""
    points = np.asarray(points, dtype=np.float64)
    fractions = np.broadcast_to(np.asarray(fractions, dtype=np.float64), (len(points),))
    w = Rotation.from_matrix(motion[:3, :3]).as_rotvec()
    angle = float(np.linalg.norm(w))
    if angle < 1e-8:
        return points + fractions[:, None] * motion[:3, 3]
    wx = np.array([[0., -w[2], w[1]], [w[2], 0., -w[0]], [-w[1], w[0], 0.]])
    jacobian = np.eye(3) + (1 - np.cos(angle)) / angle**2 * wx + (angle - np.sin(angle)) / angle**3 * wx @ wx
    velocity = np.linalg.solve(jacobian, motion[:3, 3])
    sine, cosine = np.sin(angle * fractions), np.cos(angle * fractions)
    return (points + sine[:, None] / angle * np.cross(w, points)
            + (1 - cosine[:, None]) / angle**2 * np.cross(w, np.cross(w, points))
            + fractions[:, None] * velocity + (1 - cosine[:, None]) / angle**2 * np.cross(w, velocity)
            + (angle * fractions - sine)[:, None] / angle**3 * np.cross(w, np.cross(w, velocity)))


def fractional_motion(motion: np.ndarray, fraction: float) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec(Rotation.from_matrix(motion[:3, :3]).as_rotvec() * fraction).as_matrix()
    result[:3, 3] = motion_points(np.zeros((1, 3)), motion, np.array([fraction]))[0]
    return result


class RaDelftAlignment:
    def __init__(self, calibration_path: Path, lidar_files: list[Path], ros_root: Path):
        self.path = calibration_path
        self.document = json.loads(self.path.read_text(encoding='utf-8'))
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        if self.document.get('schema_version') != 2:
            raise ValueError('RaDelft requires schema_version 2 multisensor calibration')
        scope = self.document.get('scene_scope', '').split(';', 1)[0]
        if scope and scope != ros_root.parent.name:
            raise ValueError(f'Calibration for {scope} cannot be used on {ros_root.parent.name}')
        camera = self.document['camera']
        self.K = np.asarray(camera['K'], dtype=np.float64)
        self.static_camera_from_lidar = np.asarray(self.document['transforms']['T_camera_rect_from_lidar_native'], dtype=np.float64)
        if not camera['image'].get('is_rectified') or np.any(camera.get('D', [])):
            raise ValueError('The supplied rectified JPEG requires zero distortion')
        if self.K.shape != (3, 3) or not np.isfinite(self.K).all():
            raise ValueError('Expected finite 3x3 rectified intrinsics')
        transform = self.static_camera_from_lidar
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-8)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-8)):
            raise ValueError('Camera extrinsic is not a rigid transform')
        times = np.array([timestamp_ns(p) for p in lidar_files], dtype=np.int64)
        metadata = ros_root / 'rslidar_points.topic.json'
        if metadata.is_file():
            exact = {}
            for msg in json.loads(metadata.read_text(encoding='utf-8')).get('messages', []):
                if msg.get('_data_filepath'):
                    stamp = msg.get('_timestamp_ns')
                    if stamp is None:
                        value = msg['header']['stamp']; stamp = int(value['secs']) * 1_000_000_000 + int(value['nsecs'])
                    exact[Path(msg['_data_filepath']).name] = int(stamp)
            times = np.array([exact.get(p.name, int(t)) for p, t in zip(lidar_files, times)], dtype=np.int64)
        self.timestamps = times
        motion_path = self.path.parent / self.document['timing']['motion_file']
        expected_hash = self.document['timing'].get('motion_sha256')
        if expected_hash and hashlib.sha256(motion_path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError('RaDelft motion cache checksum mismatch')
        with np.load(motion_path, allow_pickle=False) as cache:
            cache_times = cache['timestamps_ns']; self.motions = cache['transforms'].astype(np.float64)
        if (cache_times.shape != times.shape or np.any(np.abs(cache_times - times) > 1_000)
                or self.motions.shape != (len(times) - 1, 4, 4)):
            raise ValueError('RaDelft motion samples do not match scene timestamps')
        self.timing = self.document['lidar_firing_timing']

    def scan_motion(self, index: int) -> tuple[np.ndarray, int]:
        left = min(index, len(self.timestamps) - 2)
        return self.motions[left], int(self.timestamps[left + 1]) - int(self.timestamps[left])

    def load_points(self, path: Path, index: int) -> np.ndarray:
        raw = np.load(path, allow_pickle=False)
        if raw.dtype.names:
            xyz = np.column_stack([raw[name].reshape(-1) for name in ('x', 'y', 'z')]).astype(np.float64)
            intensity = raw['intensity'].reshape(-1).astype(np.float32) if 'intensity' in raw.dtype.names else np.zeros(len(xyz), dtype=np.float32)
        else:
            array = np.asarray(raw)
            if array.ndim != 2 or array.shape[1] < 3:
                raise ValueError('Invalid RaDelft point cloud')
            xyz = array[:, :3].astype(np.float64)
            intensity = array[:, 3].astype(np.float32) if array.shape[1] > 3 else np.zeros(len(xyz), dtype=np.float32)
        channels = int(self.timing['channels_per_firing'])
        nominal = int(self.timing['nominal_firings_per_scan'])
        rows = len(xyz) // channels
        if not len(xyz) or len(xyz) % channels or abs(rows - nominal) > nominal * .01:
            raise ValueError('Organized cloud does not match the calibrated firing-time model')
        valid = np.isfinite(xyz).all(axis=1)
        raw_indices = np.flatnonzero(valid)  # Preserve firing rows BEFORE removing NaN XYZ.
        offset = int(self.timing['first_firing_offset_ns']) + ((raw_indices // channels) + .5) / rows * int(self.timing['scan_duration_ns'])
        motion, span = self.scan_motion(index)
        xyz = motion_points(xyz[valid], motion, -offset / span)
        intensity = np.nan_to_num(intensity[valid], nan=0., posinf=0., neginf=0.)
        return np.column_stack([xyz, intensity]).astype(np.float32)

    def camera_transform(self, index: int, camera_timestamp_ns: int) -> np.ndarray:
        motion, span = self.scan_motion(index)
        delta = camera_timestamp_ns - int(self.timestamps[index])
        return self.static_camera_from_lidar @ fractional_motion(motion, delta / span)

    def metadata(self) -> dict:
        camera = self.document['camera']; projection = np.column_stack([self.K, np.zeros(3)])
        return {
            'calibration_id': self.document['calibration_id'], 'calibration_sha256': self.sha256,
            'camera_rgb_intrinsics': {'width': camera['image']['width'], 'height': camera['image']['height'],
                'K': self.K.tolist(), 'P': projection.tolist(), 'D': [0.] * 5, 'R': np.eye(3).tolist(), 'distortion_model': 'none_for_rectified_images'},
            'camera_rgb_projection_matrix': projection.tolist(),
            'camera_rgb_lidar_to_camera': self.static_camera_from_lidar.tolist(),
            'camera_rgb_static_lidar_to_camera': self.static_camera_from_lidar.tolist(),
            'camera_rgb_frame_id': 'left_rectified_optical', 'lidar_frame_id': 'rslidar_native_at_header',
            'lidar_deskew': {'enabled': True, 'reference': 'lidar_header', **self.timing},
            'sensor_transforms': self.document['transforms'], 'transform_status': self.document['transform_status'],
            'ego_calibration': self.document['ego'], 'limitations': self.document['limitations'],
            'world_pose_available': False,
        }
