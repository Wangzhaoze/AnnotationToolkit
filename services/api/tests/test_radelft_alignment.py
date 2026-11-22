"""Geometry regressions for importing the accepted RaDelft spatiotemporal model."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.linalg import expm

from app.adapters.radelft_alignment import RaDelftAlignment, fractional_motion, motion_points
from app.models import DatasetConfig


class AlignmentTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(); self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / 'Scene6'; self.ros = self.root / 'rosDS'
        (self.ros / 'rslidar_points').mkdir(parents=True)
        self.calroot = self.root / 'cal'; (self.calroot / 'cache').mkdir(parents=True)
        self.times = np.array([1_000_000_000, 1_100_000_000, 1_200_000_000], dtype=np.int64)
        self.twist = np.array([[0, -.03, .02, -.8], [.03, 0, -.01, .03], [-.02, .01, 0, .02], [0, 0, 0, 0.]])
        self.motion = expm(self.twist)
        np.savez(self.calroot / 'cache/motion_samples.npz', timestamps_ns=self.times, transforms=np.array([self.motion] * 2))
        self.static = np.array([[0., -1, 0, .1], [0, 0, -1, -.4], [1, 0, 0, -.3], [0, 0, 0, 1]])
        self.document = {'schema_version': 2, 'calibration_id': 'test-v4', 'scene_scope': 'Scene6; test',
            'camera': {'image': {'is_rectified': True, 'width': 1936, 'height': 1216}, 'K': [[1400, 0, 944], [0, 1400, 608], [0, 0, 1]], 'D': [0] * 5},
            'transforms': {'T_camera_rect_from_lidar_native': self.static.tolist()},
            'timing': {'motion_file': 'cache/motion_samples.npz'}, 'lidar_firing_timing': {'channels_per_firing': 2,
                'nominal_firings_per_scan': 3, 'scan_duration_ns': 100_000_000, 'first_firing_offset_ns': -115_000_000},
            'transform_status': {}, 'ego': {'T_base_link_from_lidar_native': None}, 'limitations': []}
        (self.calroot / 'calibration.json').write_text(json.dumps(self.document))
        self.raw = np.zeros(6, dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('intensity', 'f4')])
        self.raw['x'] = np.arange(6) + 10; self.raw['y'] = 2; self.raw['z'] = -1
        self.raw['intensity'] = 128; self.raw['x'][1] = np.nan; self.raw['intensity'][4] = np.nan
        self.files = []
        for stamp in self.times:
            path = self.ros / 'rslidar_points' / f'{stamp // 10**9}.{stamp % 10**9:09d}.npy'
            np.save(path, self.raw.reshape(3, 2)); self.files.append(path)
        self.alignment = RaDelftAlignment(self.calroot / 'calibration.json', self.files, self.ros)

    def test_se3_fraction_matches_matrix_exponential(self):
        points = np.array([[12, 2, 1], [15, -3, -.5], [6, 1, 0.]])
        fractions = np.array([-.7, .5, 1.4]); actual = motion_points(points, self.motion, fractions)
        expected = np.array([(expm(self.twist * a) @ np.r_[p, 1])[:3] for p, a in zip(points, fractions)])
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        np.testing.assert_allclose(fractional_motion(self.motion, -.7), expm(self.twist * -.7), atol=1e-10)

    def test_deskew_retains_nan_row_positions_and_valid_geometry(self):
        result = self.alignment.load_points(self.files[0], 0)
        indices = [0, 2, 3, 4, 5]; offsets = -115_000_000 + (np.array(indices) // 2 + .5) / 3 * 100_000_000
        xyz = np.column_stack([self.raw[k][indices] for k in ('x', 'y', 'z')])
        expected = np.array([(expm(self.twist * (-dt / 100_000_000)) @ np.r_[p, 1])[:3] for p, dt in zip(xyz, offsets)])
        np.testing.assert_allclose(result[:, :3], expected, atol=1e-6)
        self.assertEqual(len(result), 5); self.assertEqual(result[3, 3], 0.)

    def test_camera_time_is_not_applied_twice(self):
        header_points = self.alignment.load_points(self.files[0], 0)[:, :3]
        effective = self.alignment.camera_transform(0, 980_000_000)
        np.testing.assert_allclose(effective, self.static @ expm(self.twist * -.2), atol=1e-10)
        self.assertFalse(np.allclose(effective, self.static))
        projected = header_points @ effective[:3, :3].T + effective[:3, 3]
        self.assertTrue(np.isfinite(projected).all())

    def test_scene_scope_and_motion_mismatch_are_rejected(self):
        self.document['scene_scope'] = 'Scene5'
        (self.calroot / 'calibration.json').write_text(json.dumps(self.document))
        with self.assertRaisesRegex(ValueError, 'cannot be used'):
            RaDelftAlignment(self.calroot / 'calibration.json', self.files, self.ros)
        self.document['scene_scope'] = 'Scene6'
        (self.calroot / 'calibration.json').write_text(json.dumps(self.document))
        np.savez(self.calroot / 'cache/motion_samples.npz', timestamps_ns=self.times + 1_000_000, transforms=np.array([self.motion] * 2))
        with self.assertRaisesRegex(ValueError, 'do not match'):
            RaDelftAlignment(self.calroot / 'calibration.json', self.files, self.ros)

    def test_adapter_inference_and_display_share_geometry(self):
        plugin_root = Path(os.getenv('DATASET_PLUGIN_ROOT', '/workspace/services/datasets'))
        spec = importlib.util.spec_from_file_location('test_radelft_dataset', plugin_root / 'radelft/dataset.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        previous = os.environ.get('RADELFT_CACHE_ROOT'); os.environ['RADELFT_CACHE_ROOT'] = str(self.root / 'generated')
        try:
            adapter = module.RaDelftAdapter(DatasetConfig(adapter='radelft', dataset_root=str(self.root), calib_root=str(self.calroot), sequence_name='Scene6'))
        finally:
            if previous is None:os.environ.pop('RADELFT_CACHE_ROOT', None)
            else:os.environ['RADELFT_CACHE_ROOT'] = previous
        cached = np.load(adapter.get_inference_pointcloud_path(0)); display = adapter.get_frame(0)
        np.testing.assert_allclose(cached[:, :3], display.lidar_points[:, :3])
        self.assertEqual(display.calibration['calibration_id'], 'test-v4')
        self.assertIsNone(adapter.get_ego_pose(0))
        self.assertFalse((self.root / 'RAMaps').exists())


if __name__ == '__main__':unittest.main()
