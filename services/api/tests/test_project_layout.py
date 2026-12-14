import json, re, tempfile, unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from app.services import odometry_csv
from app.services.project_layout import (ProjectLayout, SceneLayout, stamp_from_iso, stamp_from_legacy, utc_stamp, version_id,
                                         write_tracklist_snapshot)

STAMP = r'\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}'


class NamingTest(unittest.TestCase):
    def test_utc_names(self):
        when = datetime(2026, 11, 28, 18, 24, 7, tzinfo=timezone.utc)
        self.assertEqual(utc_stamp(when), '2026-11-28_18-24-07')
        self.assertEqual(version_id('tracking', when), '2026-11-28_18-24-07_tracking')
        self.assertRegex(utc_stamp(), f'^{STAMP}$')
        self.assertEqual(stamp_from_legacy('trk-20261128-172407'), '2026-11-28_17-24-07')
        self.assertEqual(stamp_from_legacy('det-20261123-170947'), '2026-11-23_17-09-47')
        self.assertIsNone(stamp_from_legacy('base'))
        self.assertEqual(stamp_from_iso('2026-11-21T17:47:16.609671+00:00'), '2026-11-21_17-47-16')
        with self.assertRaises(ValueError):
            version_id('other')


class SceneLayoutTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name); self.scene = SceneLayout(self.root, 'Scene6')

    def tearDown(self):
        self.tmp.cleanup()

    def test_paths_versions_and_chain(self):
        s = self.scene
        self.assertEqual(s.root, self.root / 'scenes/Scene6'); self.assertEqual(s.cache, self.root / 'cache/Scene6')
        self.assertEqual(s.frame_file('v', 3), self.root / 'scenes/Scene6/versions/v/frames/000003.json')
        with self.assertRaises(ValueError):
            s.version_dir('../x')
        when = datetime(2026, 12, 2, 20, 30, 0, tzinfo=timezone.utc)
        first = s.new_version_id('tracking', when); s.write_version(first, dict(kind='tracking', parent=None))
        second = s.new_version_id('tracking', when); s.write_version(second, dict(kind='edits', parent=first))
        self.assertEqual((first, second), ('2026-12-02_20-30-00_tracking', '2026-12-02_20-30-00_tracking_2'))
        self.assertEqual(s.chain(second), [second, first]); self.assertEqual(s.find_child('edits', first), second)
        self.assertIsNone(s.find_child('camera-review', first))
        self.assertEqual(s.read_version(second)['id'], second)
        scene = s.update_scene(active_version=second); self.assertEqual((scene['layout'], scene['active_version']), (2, second))
        self.assertEqual(s.new_detection_id(when), '2026-12-02_20-30-00')

    def test_tracklist_snapshot_replaces_the_previous_one(self):
        directory = self.scene.version_dir('v')
        old = write_tracklist_snapshot(directory, 'a\n', datetime(2026, 12, 2, 10, 0, 0, tzinfo=timezone.utc))
        (directory / 'tracklist_notes.csv').write_text('keep')  # not a snapshot name: left alone
        new = write_tracklist_snapshot(directory, 'b\n')
        self.assertFalse(old.exists()); self.assertEqual(new.read_text(), 'b\n'); self.assertRegex(new.name, f'^tracklist_{STAMP}\\.csv$')
        self.assertEqual(self.scene.latest_tracklist('v'), new); self.assertTrue((directory / 'tracklist_notes.csv').exists())

    def test_legacy_items_are_detected(self):
        layout = ProjectLayout(self.root)
        self.assertEqual(layout.legacy_items(), [])
        (self.root / 'trk-20261128-172407').mkdir(); (self.root / 'ckpts').mkdir()
        (self.root / '74a46371-f4dd').mkdir(); (self.root / '74a46371-f4dd/manifest.json').write_text('{}')
        self.assertEqual(sorted(layout.legacy_items()), ['74a46371-f4dd', 'ckpts', 'trk-20261128-172407'])
        layout.ensure(); self.assertTrue(layout.readme.is_file()); self.assertTrue(layout.jobs.is_dir())


class OdometryCsvTest(unittest.TestCase):
    def test_roundtrip_is_lossless(self):
        rng = np.random.default_rng(0); n = 50
        poses = np.repeat(np.eye(4)[None], n, axis=0)
        poses[:, :3, :3] = Rotation.from_rotvec(rng.normal(size=(n, 3)) * np.r_[np.full(n - 2, 1.0), [3.1, 0]][:, None]).as_matrix()
        poses[:, :3, 3] = rng.normal(size=(n, 3)) * 300
        stamps = np.arange(n, dtype=np.int64) * 100_000_000 + 1_700_000_000_000_000_000
        review = rng.random(n) < .2
        with tempfile.TemporaryDirectory() as tmp:
            csv_path, json_path = odometry_csv.write_odometry(Path(tmp), '2026-11-20_18-21-00', poses, stamps, review,
                                                              dict(world_frame='map', calibration_sha256='abc'))
            self.assertEqual(csv_path.name, 'odometry_2026-11-20_18-21-00.csv'); self.assertEqual(odometry_csv.latest_odometry(Path(tmp)), csv_path)
            self.assertEqual(csv_path.read_text().splitlines()[0], ','.join(odometry_csv.COLUMNS))
            data = odometry_csv.read_odometry(csv_path)
            self.assertLess(np.abs(data['poses'] - poses).max(), 1e-9)
            np.testing.assert_array_equal(data['timestamps_ns'], stamps); np.testing.assert_array_equal(data['review_required'], review)
            self.assertEqual((data['world_frame'], data['calibration_sha256'], data['frames']), ('map', 'abc', n))
            self.assertEqual(json.loads(json_path.read_text())['review_required_frames'], int(review.sum()))


if __name__ == '__main__':
    unittest.main()
