import io, json, sqlite3, tempfile, unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from app.models import SequenceSummary
from app.services.annotation_store import AnnotationStore
from app.services.odometry_csv import read_odometry
from app.tools.migrate_project_layout import main

SID = '74a46371-f4dd-53d5-b3dd-ab8f6949477a'; FRAMES = 3


def write(path: Path, value, indent=None):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=indent))


def legacy_project(root: Path, complete: bool = True) -> None:
    """The layout of older toolkit versions: annotations/<sequence>/..., detection_runs/, odometry/<scene>/ ..."""
    write(root / 'project.json', dict(name='p', root_path='/annotation-v1'))
    seq = root / 'annotations' / SID
    write(seq / 'manifest.json', dict(sequence_id=SID, sequence_name='Scene6', class_names=['car'], total_frames=FRAMES,
                                      updated_at='2026-11-21T17:47:16.609671+00:00'), indent=2)
    write(seq / 'frames/000000.json', dict(frame_index=0, annotations=[], annotations_2d=[], meta={}), indent=2)
    trk = seq / 'tracking_runs/trk-20261128-164321'
    for i in range(FRAMES if complete else FRAMES - 1):
        box = dict(id=f'k-{i}', class_name='car', score=.9, center=dict(x=10., y=0., z=0.), size=dict(x=4., y=2., z=1.5), yaw=0., track_id='T00001',
                   tracking=dict(pipeline_run='trk-20261128-164321'), detection=dict(detection_run='det-20261123-170947'))
        write(trk / f'frames/{i:06d}.json', dict(frame_index=i, annotations=[box], meta=dict(tracking_run_id='trk-20261128-164321')))
    write(trk / 'run.json', dict(run_id='trk-20261128-164321', status='complete', parent_layer=None, method='studio_pipeline', detection_run='det-20261123-170947'))
    write(trk / 'report.json', dict(run_id='trk-20261128-164321', created='2026-11-28T16:44:44+00:00', totals=dict(tracks=1)))
    studio = seq / 'tracking_runs/trk-20261128-164321_studio'
    write(studio / 'frames/000001.json', dict(frame_index=1, annotations=[], meta={}), indent=2)
    write(studio / 'run.json', dict(run_id=studio.name, status='complete', parent_layer='trk-20261128-164321', config=dict(method='annotation_studio')))
    write(seq / 'active_layer.json', dict(run_id=studio.name)); write(seq / 'previous_active_layer.json', dict(run_id='trk-20261128-164321'))
    write(seq / 'pipeline/state.json', dict(detection='det-20261123-170947', tracking='trk-20261128-164321'))
    (seq / 'studio').mkdir(); db = sqlite3.connect(seq / 'studio/history.sqlite')
    db.execute('CREATE TABLE actions(id TEXT PRIMARY KEY,created TEXT,kind TEXT,label TEXT,status TEXT,frames TEXT,payload TEXT)')
    db.execute('INSERT INTO actions VALUES(?,?,?,?,?,?,?)', ('a', '', 'edit', 'e', 'done', '[1]', json.dumps(dict(layer=studio.name)))); db.commit(); db.close()
    write(root / 'detection_runs/Scene6/det-20261123-170947/config.json', dict(run_id='det-20261123-170947'))
    poses = np.repeat(np.eye(4)[None], FRAMES, axis=0); poses[:, 0, 3] = [0., 1.5, 3.25]
    (root / 'odometry/Scene6/lidar_tracking_v1').mkdir(parents=True)
    np.savez_compressed(root / 'odometry/Scene6/lidar_tracking_v1/poses.npz', T_map_from_lidar=poses, timestamps_ns=np.arange(FRAMES, dtype=np.int64) + 10,
                        review_required=np.zeros(FRAMES, bool), calibration_sha256=np.array('abc'), world_frame=np.array('map'))
    write(root / 'odometry/Scene6/audit/audit.json', {})
    (root / 'ckpts/openpcdet').mkdir(parents=True); (root / 'ckpts/openpcdet/m.pth').write_bytes(b'w')
    (root / 'cache/radelft/Scene6/points/x').mkdir(parents=True); (root / 'cache/radelft/Scene6/points/x/f.npy').write_bytes(b'p')
    (root / 'notes').mkdir()


def run(*args) -> tuple[int, str]:
    out = io.StringIO()
    with redirect_stdout(out):
        code = main([str(a) for a in args])
    return code, out.getvalue()


class MigrationTest(unittest.TestCase):
    def test_old_layout_is_converted_and_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); legacy_project(root)
            code, text = run(root)
            self.assertEqual(code, 0, text); self.assertIn('Dry run', text); self.assertFalse((root / 'scenes').exists())
            code, text = run(root, '--apply')
            self.assertEqual(code, 0, text)
            scene = json.loads((root / 'scenes/Scene6/scene.json').read_text())
            tracking, edits, base = '2026-11-28_16-43-21_tracking', scene['active_version'], '2026-11-21_17-47-16_base'
            self.assertTrue(edits.endswith('_edits')); self.assertEqual((scene['previous_version'], scene['base_version']), (tracking, base))
            versions = root / 'scenes/Scene6/versions'
            self.assertEqual(json.loads((versions / edits / 'version.json').read_text())['parent'], tracking)
            frame = json.loads((versions / tracking / 'frames/000002.json').read_text())
            self.assertEqual((frame['meta']['tracking_run_id'], frame['annotations'][0]['detection']['detection_run']), (tracking, '2026-11-23_17-09-47'))
            self.assertEqual(json.loads((root / 'scenes/Scene6/pipeline_state.json').read_text()), dict(detection='2026-11-23_17-09-47', tracking=tracking))
            db = sqlite3.connect(root / 'scenes/Scene6/history/studio_history.sqlite')
            self.assertEqual(json.loads(db.execute('SELECT payload FROM actions').fetchone()[0])['layer'], edits); db.close()
            self.assertTrue((root / 'scenes/Scene6/detections/2026-11-23_17-09-47/config.json').is_file())
            self.assertTrue((root / 'scenes/Scene6/odometry/reports/audit/audit.json').is_file())
            odo = read_odometry(next((root / 'scenes/Scene6/odometry').glob('odometry_*.csv')))
            self.assertEqual(odo['poses'][2, 0, 3], 3.25); self.assertEqual(odo['calibration_sha256'], 'abc')
            self.assertFalse((root / 'checkpoints').exists()); self.assertTrue((root / 'cache/Scene6/points/x/f.npy').is_file())
            backup, = root.glob('_legacy_backup_*')
            self.assertTrue((backup / 'annotations' / SID / 'manifest.json').is_file()); self.assertTrue((backup / 'cache/radelft').is_dir())
            self.assertTrue((backup / 'ckpts/openpcdet/m.pth').is_file()); self.assertIn('assets adopt', text)
            self.assertTrue((root / 'notes').is_dir())  # unknown items stay where they are
            self.assertEqual(json.loads((root / 'project.json').read_text())['layout'], 2); self.assertTrue((root / 'README.md').is_file())
            # The store reads the converted scene: the edits version on top of the tracking version.
            store = AnnotationStore(str(root))
            store.initialize_sequence(SequenceSummary(id=SID, name='Scene6', class_names=['car'], total_frames=FRAMES, fps=10.0))
            self.assertEqual(store.active_version(SID), edits)
            self.assertEqual([len(store.get_annotations(SID, i)) for i in range(FRAMES)], [1, 0, 1])
            self.assertEqual(store.get_legacy_detection_annotations(SID, 0), [])
            code, text = run(root, '--apply'); self.assertEqual(code, 1); self.assertIn('already has scenes/', text)

    def test_loose_copy_of_a_run_in_the_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); legacy_project(root)
            full = root / 'annotations' / SID / 'tracking_runs/trk-20261128-164321'; loose = root / 'trk-20261128-164321'
            (loose / 'frames').mkdir(parents=True)
            for name in ('run.json', 'report.json', 'frames/000000.json'):
                (loose / name).write_bytes((full / name).read_bytes())
            (loose / 'frames/000001.json').write_bytes(b'')  # copy cut off here
            code, text = run(root, '--apply')
            self.assertEqual(code, 0, text); self.assertIn('incomplete copy', text)
            frames = root / 'scenes/Scene6/versions/2026-11-28_16-43-21_tracking/frames'
            self.assertEqual(len(list(frames.glob('*.json'))), FRAMES)
            backup, = root.glob('_legacy_backup_*'); self.assertTrue((backup / loose.name / 'run.json').is_file()); self.assertFalse(loose.exists())

    def test_two_different_copies_of_a_run_stop_the_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); legacy_project(root)
            loose = root / 'trk-20261128-164321'
            write(loose / 'run.json', dict(run_id=loose.name, status='complete', method='studio_pipeline'))
            write(loose / 'frames/000000.json', dict(frame_index=0, annotations=[], meta={}))
            code, text = run(root, '--apply')
            self.assertEqual(code, 2); self.assertIn('exists twice with different content', text); self.assertFalse((root / 'scenes').exists())

    def test_incomplete_tracking_version_stops_the_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); legacy_project(root, complete=False)
            code, text = run(root, '--apply')
            self.assertEqual(code, 2); self.assertIn('has 2/3 frames; missing 2', text)
            self.assertFalse((root / 'scenes').exists()); self.assertTrue((root / 'ckpts').is_dir()); self.assertEqual(list(root.glob('_legacy_backup_*')), [])


if __name__ == '__main__':
    unittest.main()
