import json, math, shutil, sqlite3, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from app.services.annotation_store import AnnotationStore
from app.services.camera_review import CameraReviewService
from app.services.camera_review_geometry import fingerprint
from app.services.studio import StudioConflict, StudioService
from app.services.studio_geometry import box_from_cluster, fit_to_points, from_world, to_world, xyz

FRAMES = 6


def box(i, track='T1', x=12.0, cls='car'):
    return dict(id=f'{track}-{i}', class_name=cls, score=.9, center=dict(x=x + i, y=0., z=0.), size=dict(x=4., y=2., z=1.6), yaw=0., roll=0., pitch=0.,
                source_stage='detected', source_model='detector', track_id=track, world_frame='map', tracking=dict(origin='measurement', point_support=dict(points=50)))


class FakeAdapter:
    def __init__(self, poses):
        self._tracking_poses = poses; self._tracking_pose_review = np.zeros(len(poses), bool)

    def _load_tracking_odometry(self):
        pass

    def get_tracking_pose_info(self, index):
        return dict(world_frame='map')

    def get_frame_summary(self, index):
        return dict(timestamp=100 + 0.1 * index)


class FakeRegistry:
    def __init__(self, poses):
        self.adapter = FakeAdapter(poses)

    def get(self, sid):
        return SimpleNamespace(adapter=self.adapter)

    def get_summary(self, sid):
        return SimpleNamespace(name='Scene', total_frames=FRAMES, model_dump=lambda: dict(id=sid, total_frames=FRAMES))


class GeometryTest(unittest.TestCase):
    def test_grow_anchors_the_visible_face(self):
        b = box(0); rng = np.random.default_rng(0)
        # Only the near (sensor-facing) rear face is visible, but it is wider than the box.
        pts = np.column_stack([np.full(80, 10.1), rng.uniform(-1.4, 1.4, 80), rng.uniform(-.7, .7, 80)])
        fitted = fit_to_points(b, pts, 'grow')
        self.assertGreater(fitted['size']['y'], 2.6); self.assertAlmostEqual(fitted['size']['x'], 4.0)
        self.assertLess(abs(fitted['center']['x'] - fitted['size']['x'] / 2 - 10.05), .1)

    def test_keep_moves_without_resizing(self):
        b = box(0); pts = np.column_stack([np.linspace(14.5, 18.5, 60), np.full(60, 3.), np.linspace(-.7, .7, 60)])
        fitted = fit_to_points(b, pts, 'keep')
        # A flat wall of returns at y=3 is the near face; the box extends away from the sensor.
        self.assertEqual(fitted['size'], b['size']); self.assertAlmostEqual(fitted['center']['y'] - 1.0, 2.95, places=3)

    def test_cluster_box_uses_class_prior_and_point_orientation(self):
        rng = np.random.default_rng(1); angle = .5; along = rng.uniform(-1.5, 1.5, 200)
        pts = np.column_stack([20 + along * math.cos(angle), 4 + along * math.sin(angle), rng.uniform(-.6, .6, 200)])
        b = box_from_cluster(pts, 'car', reference_yaw=.4)
        self.assertLess(abs(b['yaw'] - angle), .06); self.assertGreaterEqual(b['size']['x'], 4.39)

    def test_world_roundtrip(self):
        pose = np.eye(4); pose[:3, :3] = Rotation.from_euler('xyz', [.05, -.02, 1.1]).as_matrix(); pose[:3, 3] = [5, -3, 1]
        b = dict(box(0), yaw=.3, roll=.01, pitch=.02); w = to_world(pose, b); back = from_world(pose, w['world_center'], w['world_rotation_xyzw'])
        np.testing.assert_allclose(xyz(back['center']), xyz(b['center']), atol=1e-9); self.assertAlmostEqual(back['yaw'], .3)


class StudioEditsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); root = Path(self.tmp.name); self.sid = 'seq'
        self.root = root; self.store = AnnotationStore(str(root)); self.base = root / 'scenes/seq/versions/base'; (self.base / 'frames').mkdir(parents=True)
        self.poses = np.repeat(np.eye(4)[None], FRAMES, axis=0)
        for i in range(FRAMES):
            self.poses[i, :3, 3] = [2. * i, 0, 0]
        for i in range(FRAMES):
            boxes = [box(i)] + ([box(i, 'T2', x=30, cls='pedestrian')] if i < 2 else [])
            for b in boxes:
                b.update(to_world(self.poses[i], b))
            (self.base / 'frames' / f'{i:06d}.json').write_text(json.dumps(dict(frame_index=i, annotations=boxes, annotations_2d=[])))
        (self.base / 'version.json').write_text(json.dumps(dict(id='base', kind='tracking', status='complete', parent=None)))
        self.store.scene(self.sid).update_scene(active_version='base')
        self.originals = {p.name: p.read_bytes() for p in (self.base / 'frames').iterdir()}
        # Camera review run with one problem issue on T1 in frame 2.
        run = root / 'scenes/seq/camera_review/review'; (run / 'analysis/a').mkdir(parents=True)
        cfg = dict(run_id='review', input_tracking_run='base', poses='poses.npz', prompts=['car', 'person'])
        (run / 'config.json').write_text(json.dumps(dict(config=cfg))); (run / 'active_analysis.json').write_text(json.dumps(dict(path='analysis/a/review.sqlite', status='complete')))
        db = sqlite3.connect(run / 'analysis/a/review.sqlite')
        db.executescript('CREATE TABLE issues(id TEXT PRIMARY KEY,frame_index INTEGER,track_id TEXT,class_name TEXT,category TEXT,issue_type TEXT,payload TEXT);'
                         'CREATE TABLE tracks(track_id TEXT PRIMARY KEY,category TEXT,good_views INTEGER,payload TEXT);')
        b = json.loads((self.base / 'frames/000002.json').read_text())['annotations'][0]
        row = dict(id='issue2', frame_index=2, annotation_id=b['id'], track_id='T1', class_name='car', category='problem', issue_types=['undersized_box'],
                   annotation_hash=fingerprint(b), metrics=dict(score=.9), reasons=[])
        db.execute('INSERT INTO issues VALUES(?,?,?,?,?,?,?)', ('issue2', 2, 'T1', 'car', 'problem', 'undersized_box', json.dumps(row))); db.commit(); db.close()
        self.review = CameraReviewService(self.store)
        self.studio = StudioService(self.store, FakeRegistry(self.poses), self.review, 'http://worker'); self.studio.snapshot_delay = None

    def tearDown(self):
        self.tmp.cleanup()

    def assert_originals(self):
        self.assertEqual({p.name: p.read_bytes() for p in (self.base / 'frames').iterdir()}, self.originals)

    def frame(self, i):
        return {b['id']: b for b in self.studio.frame_boxes(self.sid, i)['boxes']}

    def test_edit_goes_to_child_layer_and_undo_redo_restore(self):
        rev = self.frame(2)['T1-2']['_rev']
        r = self.studio.edit(self.sid, dict(kind='edit', label='move', issue_ids=['issue2'],
                                            changes=[dict(frame_index=2, ops=[dict(op='update', id='T1-2', rev=rev, set=dict(center=dict(x=20, y=1, z=0)))])]))
        self.assertTrue(r['layer'].endswith('_camera-review')); self.assert_originals()
        self.assertEqual(self.store.scene(self.sid).read_version(r['layer'])['parent'], 'base')
        self.assertEqual(self.studio.session(self.sid)['layers']['chain'], [r['layer'], 'base'])
        edited = self.frame(2)['T1-2']
        self.assertEqual(edited['source_stage'], 'manual'); self.assertTrue(edited['track_locked'])
        self.assertAlmostEqual(edited['world_center']['x'], 24.0)  # pose translation x=4 at frame 2
        self.assertEqual(self.review.issue(self.sid, 'issue2')[0]['review_status'], 'resolved')
        self.studio.undo(self.sid, r['action_id'])
        self.assertEqual(self.frame(2)['T1-2']['center']['x'], 14.); self.assertEqual(self.review.issue(self.sid, 'issue2')[0]['review_status'], 'pending')
        self.studio.redo(self.sid, r['action_id']); self.assertEqual(self.frame(2)['T1-2']['center']['x'], 20)
        self.assertEqual(self.review.issue(self.sid, 'issue2')[0]['review_status'], 'resolved'); self.assert_originals()

    def test_studio_edits_version_history_and_tracklist_snapshot(self):
        shutil.rmtree(self.root / 'scenes/seq/camera_review')  # no camera review: edits get their own version
        first = self.studio.edit(self.sid, dict(changes=[dict(frame_index=1, ops=[dict(op='update', id='T1-1', set=dict(yaw=.2))])]))
        second = self.studio.edit(self.sid, dict(changes=[dict(frame_index=3, ops=[dict(op='delete', id='T1-3')])]))
        scene = self.store.scene(self.sid); layer = first['layer']
        self.assertTrue(layer.endswith('_edits')); self.assertEqual(second['layer'], layer)
        self.assertEqual(scene.read_version(layer)['kind'], 'edits'); self.assertEqual(scene.read_version(layer)['parent'], 'base')
        self.assertEqual(sorted(p.name for p in scene.frames_dir(layer).iterdir()), ['000001.json', '000003.json']); self.assert_originals()
        self.assertTrue(scene.history_db.is_file()); self.assertTrue((scene.actions / f"{first['action_id']}.json").is_file())
        path = self.studio.write_snapshot(self.sid)
        self.assertEqual(path.parent, scene.version_dir(layer)); self.assertRegex(path.name, r'^tracklist_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.csv$')
        rows = path.read_text().splitlines()
        self.assertEqual(len(rows), 1 + (FRAMES - 1) + 2)  # header, T1 in every frame but 3, T2 in frames 0-1
        self.assertIn('T1-1', path.read_text()); self.assertNotIn('T1-3', path.read_text())
        self.assertEqual(self.studio.backfill_snapshots(self.sid), ['base']); self.assertIsNotNone(scene.latest_tracklist('base'))

    def test_stale_revision_is_refused(self):
        with self.assertRaises(StudioConflict):
            self.studio.edit(self.sid, dict(changes=[dict(frame_index=2, ops=[dict(op='delete', id='T1-2', rev='old')])]))
        self.assertIn('T1-2', self.frame(2))

    def test_undo_refuses_to_overwrite_a_newer_edit(self):
        first = self.studio.edit(self.sid, dict(changes=[dict(frame_index=1, ops=[dict(op='update', id='T1-1', set=dict(size=dict(x=5, y=2, z=1.6)))])]))
        self.studio.edit(self.sid, dict(changes=[dict(frame_index=1, ops=[dict(op='update', id='T1-1', set=dict(yaw=.2))])]))
        with self.assertRaises(StudioConflict):
            self.studio.undo(self.sid, first['action_id'])

    def test_track_class_and_delete_ops_cover_every_frame(self):
        r = self.studio.edit(self.sid, dict(kind='apply_suggestion', track_ops=[dict(op='set_class', track_id='T1', class_name='van')]))
        self.assertEqual(len(r['frames']), FRAMES); self.assertTrue(all(self.frame(i)['T1-%d' % i]['class_name'] == 'van' for i in range(FRAMES)))
        d = self.studio.edit(self.sid, dict(kind='delete_track', track_ops=[dict(op='delete', track_id='T2')], resolve_tracks=['T2']))
        self.assertEqual(d['frames'], [0, 1]); self.assertNotIn('T2-0', self.frame(0))
        self.studio.undo(self.sid, d['action_id']); self.assertIn('T2-0', self.frame(0)); self.assert_originals()

    def test_static_track_keeps_one_map_pose_in_every_frame(self):
        # Pin T1 to its frame-3 map pose; the ego moves 2 m per frame, so LiDAR x must fall by 2 m per frame.
        ref = self.frame(3)['T1-3']; w = xyz(ref['world_center']).tolist(); q = Rotation.from_euler('z', .4).as_quat().tolist()
        r = self.studio.edit(self.sid, dict(kind='edit', track_ops=[dict(op='set_static', track_id='T1', w=w, q=q, skip_frames=[5])]))
        self.assertEqual(r['frames'], [0, 1, 2, 3, 4])
        for i in range(5):
            b = self.frame(i)['T1-%d' % i]
            self.assertAlmostEqual(b['center']['x'], w[0] - 2 * i, places=6); self.assertAlmostEqual(b['yaw'], .4, places=6)
            self.assertEqual(b['motion_state'], 'static'); np.testing.assert_allclose(xyz(b['world_center']), w, atol=1e-9)
        self.assertNotIn('motion_state', self.frame(5)['T1-5'])
        m = self.studio.edit(self.sid, dict(track_ops=[dict(op='set_motion', track_id='T1', motion='dynamic')]))
        self.assertEqual(self.frame(0)['T1-0']['motion_state'], 'dynamic'); self.assertAlmostEqual(self.frame(0)['T1-0']['center']['x'], w[0])
        with self.assertRaises(ValueError):
            self.studio.edit(self.sid, dict(track_ops=[dict(op='set_motion', track_id='T1', motion='parked')]))
        self.studio.undo(self.sid, m['action_id']); self.studio.undo(self.sid, r['action_id']); self.assert_originals()
        self.assertEqual(self.frame(0)['T1-0']['center']['x'], 12.)

    def test_static_object_is_filled_where_it_is_seen(self):
        # T2 exists in frames 0-1. Pinned at its frame-0 map pose (world x=30), it sits at LiDAR x = 30 - 2f.
        w = [30., 0., 0.]; q = [0., 0., 0., 1.]; size = dict(x=4., y=2., z=1.6)
        seen = {2, 3}  # returns inside the box only in frames 2 and 3
        self.studio._points = lambda sid, f: np.array([[30 - 2 * f + .5, .2, 0.]] * 5 if f in seen else [[0., 0., 0.]])
        span = self.studio.static_span(self.sid, 'T2', w, q, size)
        self.assertEqual(span['fill'], [2, 3]); self.assertEqual(span['hidden'], 2); self.assertEqual(span['existing'], 2)
        r = self.studio.edit(self.sid, dict(track_ops=[dict(op='set_static', track_id='T2', w=w, q=q, size=size, class_name='pedestrian', fill_frames=span['fill'])]))
        self.assertEqual(r['frames'], [0, 1, 2, 3])
        for f in range(4):
            b = next(b for b in self.frame(f).values() if b['track_id'] == 'T2')
            self.assertAlmostEqual(b['center']['x'], 30 - 2 * f); self.assertEqual(b['motion_state'], 'static')
        self.assertEqual(self.frame(3)['T2-studio-000003']['source_stage'], 'static_fill')
        self.studio.undo(self.sid, r['action_id']); self.assertFalse(any(b['track_id'] == 'T2' for b in self.frame(3).values())); self.assert_originals()
        # Pinned at world x=24, T2 lands on T1 in frame 4 (both at LiDAR x=16): reported, not filled.
        self.studio._points = lambda sid, f: np.array([[24 - 2 * f, 0., 0.]] * 5)
        crowded = self.studio.static_span(self.sid, 'T2', [24., 0., 0.], q, size)
        self.assertEqual(crowded['fill'], [2, 3, 5]); self.assertEqual(crowded['overlaps'], {'T1': [4]})

    def test_interpolation_follows_world_motion_between_keyframes(self):
        self.studio.edit(self.sid, dict(track_ops=[dict(op='delete', track_id='T1', frames=[2, 3])]))
        r = self.studio.edit(self.sid, dict(track_ops=[dict(op='interpolate', track_id='T1', **{'from': 1, 'to': 4})]))
        self.assertEqual(r['frames'], [2, 3])
        for i in (2, 3):
            b = next(b for b in self.frame(i).values() if b['track_id'] == 'T1')
            # World x grows by 3 m per frame (1 m object + 2 m ego); in LiDAR coordinates by 1 m.
            self.assertAlmostEqual(b['center']['x'], 12 + i, places=6); self.assertEqual(b['source_stage'], 'interpolated')

    def test_keyframes_and_interpolation_are_one_undoable_action(self):
        k0 = dict(class_name='car', track_id='M1', id='M1-0', center=dict(x=20, y=5, z=0), size=dict(x=4, y=2, z=1.5), yaw=0.)
        k3 = dict(k0, id='M1-3', center=dict(x=17, y=5, z=0))  # map x: 20 at frame 0, 23 at frame 3
        r = self.studio.edit(self.sid, dict(kind='add_track', changes=[dict(frame_index=0, ops=[dict(op='add', box=k0)]), dict(frame_index=3, ops=[dict(op='add', box=k3)])],
                                            interpolate=[{'track_id': 'M1', 'from': 0, 'to': 3}]))
        self.assertEqual(r['frames'], [0, 1, 2, 3])
        self.assertAlmostEqual(next(b for b in self.frame(1).values() if b['track_id'] == 'M1')['center']['x'], 19)
        self.studio.undo(self.sid, r['action_id'])
        self.assertFalse(any(b['track_id'] == 'M1' for i in range(4) for b in self.frame(i).values())); self.assert_originals()

    def test_adding_a_duplicate_track_in_a_frame_is_rejected(self):
        with self.assertRaises(ValueError):
            self.studio.edit(self.sid, dict(changes=[dict(frame_index=0, ops=[dict(op='add', box=dict(class_name='car', track_id='T1', center=dict(x=1, y=1, z=0), size=dict(x=4, y=2, z=1.5)))])]))

    def test_index_tracks_short_track_check_and_cases(self):
        tracks = {t['track_id']: t for t in self.studio.tracks(self.sid)}
        self.assertEqual(tracks['T1']['count'], FRAMES); self.assertEqual(tracks['T2']['count'], 2)
        cases = self.studio.cases(self.sid)['items']
        # T2, a pedestrian, moves 2 m per frame on the map in this fixture: also a position jump.
        self.assertEqual({c['id'] for c in cases}, {'cam:T1', 'lidar:short_track:T2:0', 'lidar:position_jump:T2:1'})
        self.assertEqual(next(c for c in cases if c['id'] == 'cam:T1')['keyframe']['frame_index'], 2)
        r = self.studio.edit(self.sid, dict(kind='ignore', case_ids=['lidar:short_track:T2:0']))
        self.assertNotIn('lidar:short_track:T2:0', {c['id'] for c in self.studio.cases(self.sid)['items']})
        self.studio.undo(self.sid, r['action_id']); self.assertIn('lidar:short_track:T2:0', {c['id'] for c in self.studio.cases(self.sid)['items']})

    def add_static(self, tid, frames, world_x=40., cls='car'):
        """A parked object: same map position (x=world_x) in every given frame; the ego moves 2 m per frame."""
        changes = [dict(frame_index=f, ops=[dict(op='add', box=dict(id=f'{tid}-{f}', track_id=tid, class_name=cls, center=dict(x=world_x - 2 * f, y=5., z=0.),
                                                                     size=dict(x=4., y=2., z=1.6), yaw=0.))]) for f in frames]
        return self.studio.edit(self.sid, dict(kind='add_track', changes=changes))

    def test_motion_comes_from_map_positions_unless_set(self):
        self.add_static('S1', [0, 1, 2, 3])
        tracks = {t['track_id']: t for t in self.studio.tracks(self.sid)}
        self.assertEqual((tracks['S1']['motion'], tracks['S1']['motion_source']), ('static', 'auto'))
        self.assertEqual(tracks['T1']['motion'], 'moving')  # 3 m per frame on the map
        self.assertEqual(tracks['T2']['motion'], 'uncertain')  # two boxes only
        self.studio.edit(self.sid, dict(track_ops=[dict(op='set_motion', track_id='S1', motion='dynamic')]))
        s1 = next(t for t in self.studio.tracks(self.sid) if t['track_id'] == 'S1')
        self.assertEqual((s1['motion'], s1['motion_source']), ('moving', 'manual'))

    def test_static_objects_get_no_camera_problems(self):
        self.assertIn('cam:T1', {c['id'] for c in self.studio.cases(self.sid)['items']})
        self.assertTrue(any(i['source'] == 'camera' for i in self.studio.frame_issues(self.sid, 2)['issues']))
        w = xyz(self.frame(2)['T1-2']['world_center']).tolist()
        self.studio.edit(self.sid, dict(track_ops=[dict(op='set_static', track_id='T1', w=w, q=[0., 0., 0., 1.])]))
        self.assertNotIn('cam:T1', {c['id'] for c in self.studio.cases(self.sid)['items']})
        self.assertFalse(any(i['source'] == 'camera' for i in self.studio.frame_issues(self.sid, 2)['issues']))
        self.assertFalse(self.studio.track(self.sid, 'T1')['camera_checks'])

    def test_duplicates_and_objects_list(self):
        # D1 boxes T1's object again in frames 0-2.
        changes = [dict(frame_index=f, ops=[dict(op='add', box=dict(id=f'D1-{f}', track_id='D1', class_name='car', center=dict(x=12. + f + .2, y=.1, z=0.),
                                                                     size=dict(x=4., y=2., z=1.6), yaw=0.))]) for f in range(3)]
        self.studio.edit(self.sid, dict(changes=changes))
        dup = next(c for c in self.studio.cases(self.sid, 'all', 'lidar')['items'] if c['rule'] == 'duplicate')
        self.assertEqual((dup['track_id'], dup['merge_into'], dup['frames']), ('D1', 'T1', [0, 1, 2]))
        objects = self.studio.objects(self.sid)
        by_id = {o['track_id']: o for o in objects['tracks']}
        self.assertEqual(by_id['T1']['open'], {'undersized_box': 1}); self.assertEqual(by_id['T1']['status'], 'open')
        self.assertIn('duplicate', by_id['D1']['open']); self.assertEqual(objects['missing'], [])

    def test_static_plan_pins_and_fills_where_seen(self):
        self.add_static('S1', [0, 1, 2])
        # Returns at the parked object's place in frames 3 and 4 only.
        self.studio._points = lambda sid, f: np.array([[40. - 2 * f, 5., 0.]] * 5 if f in (3, 4) else [[0., 0., 0.]])
        pin = self.studio.pin(self.sid, 'S1')
        np.testing.assert_allclose(pin['w'][:2], [40., 5.], atol=1e-6); self.assertEqual(pin['class_name'], 'car')
        plan = self.studio.static_plan(self.sid)
        s1 = next(t for t in plan['per_track'] if t['track_id'] == 'S1')
        self.assertEqual(s1['fill'], [3, 4]); self.assertEqual(plan['tracks'], 1)
        r = self.studio.static_apply(self.sid)
        self.assertEqual(r['frames'], [0, 1, 2, 3, 4])
        b = self.frame(4)['S1-studio-000004']
        self.assertAlmostEqual(b['center']['x'], 32.); self.assertEqual(b['motion_state'], 'static')
        self.assertEqual(next(t for t in self.studio.tracks(self.sid) if t['track_id'] == 'S1')['motion_source'], 'manual')
        self.studio.undo(self.sid, r['action_id']); self.assertNotIn('S1-studio-000004', self.frame(4))

    def test_index_sees_edits_immediately(self):
        self.studio.tracks(self.sid)
        self.studio.edit(self.sid, dict(track_ops=[dict(op='relabel', track_id='T2', new_track_id='T9')]))
        ids = {t['track_id'] for t in self.studio.tracks(self.sid)}
        self.assertIn('T9', ids); self.assertNotIn('T2', ids)


if __name__ == '__main__':
    unittest.main()
