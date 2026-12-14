import json, tempfile, unittest, zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.services.annotation_store import AnnotationStore
from app.services.camera_review import CameraReviewService
from app.services.studio import StudioService
from app.services.studio_pipeline import DEFAULT_SETTINGS, PipelineService, bev_overlap, filter_frame, link_static, link_tracks, summarize_track
from app.services.studio_tracklist import COLUMNS, parse_csv

FRAMES = 8
KITTI = dict(id='kitti', model='kitti_model', enabled=True, min_score=0.5, track_min_score=0.6, classes={'Car': 'car', 'Pedestrian': 'pedestrian'})
NUSC = dict(id='nuscenes', model='nusc_model', enabled=True, min_score=0.3, track_min_score=0.4, classes={'truck': 'van', 'bus': 'bus'})
FILTER = dict(DEFAULT_SETTINGS['filter'], min_points=5)


def rows(*boxes):
    """Raw rows of one frame: (name, score, x, y, l, w, yaw, points)."""
    return dict(names=np.array([b[0] for b in boxes] or [], dtype=str), score=np.array([b[1] for b in boxes], dtype=np.float32),
                box=np.array([[b[2], b[3], 0, b[4], b[5], 1.6, b[6]] for b in boxes], dtype=np.float32).reshape(-1, 7),
                points=np.array([b[7] for b in boxes], dtype=np.int32))


class GeometryTest(unittest.TestCase):
    def test_overlap_over_smaller_box(self):
        self.assertAlmostEqual(bev_overlap((0, 0, 4, 2, 0), (0, 0, 4, 2, 0)), 1.0)
        self.assertAlmostEqual(bev_overlap((0, 0, 4, 2, 0), (0, 0, 2, 1, 0.3)), 1.0)
        self.assertEqual(bev_overlap((0, 0, 4, 2, 0), (10, 0, 4, 2, 0)), 0.0)
        self.assertAlmostEqual(bev_overlap((0, 0, 4, 2, 0), (2, 0, 4, 2, 0)), 0.5, places=6)

    def test_in_front_uses_all_eight_corners(self):
        from app.services.studio_geometry import in_front
        box = lambda x, yaw=0.0, pitch=0.0: dict(center=dict(x=x, y=5, z=0), size=dict(x=4, y=2, z=1.5), yaw=yaw, pitch=pitch, roll=0.0)
        self.assertTrue(in_front(box(-1.9))); self.assertFalse(in_front(box(-2.1)))
        self.assertTrue(in_front(box(-2.1, yaw=0.3)))  # turned: a corner reaches past the sensor
        self.assertTrue(in_front(box(-2.1, pitch=0.4)))  # tilted: a top corner does


class JumpCheckTest(unittest.TestCase):
    def test_two_boxes_of_a_track_in_one_frame(self):
        from app.services.studio_index import _jumps
        row = lambda x: dict(s=[4, 2, 1.6], w=[x, 0, 0], q=None)
        out = _jumps('T1', dict(motion='dynamic', class_name='car'), [(0, row(0)), (1, row(1)), (1, row(9)), (2, row(2))])
        self.assertEqual([c['rule'] for c in out], [])


class FilterTest(unittest.TestCase):
    def test_same_model_class_competition(self):
        frame = rows(('car', .6, 10, 0, 4.5, 2, 0, 80), ('truck', .35, 10.2, 0, 5, 2.1, 0, 80), ('bus', .5, 30, 5, 11, 2.8, 0, 200))
        stats = Counter(); kept = filter_frame([(NUSC, frame)], FILTER, stats)
        self.assertEqual([c['label'] for c in kept], ['bus']); self.assertEqual(stats['class_competition'], 1)
        kept = filter_frame([(NUSC, frame)], dict(FILTER, class_competition=False), Counter())
        self.assertEqual(sorted(c['label'] for c in kept), ['bus', 'van'])

    def test_only_boxes_with_a_corner_ahead_are_kept(self):
        frame = rows(('Car', .9, -1.5, 8, 4.5, 2, 0, 80), ('Car', .9, -2.5, -8, 4.5, 2, 0, 80), ('Car', .9, -2.3, 20, 4.5, 2, 0.5, 80))
        stats = Counter(); kept = filter_frame([(KITTI, frame)], FILTER, stats)
        # Front corners at +0.75 m and (turned) +0.15 m; the centre does not decide.
        self.assertEqual([c['box'][0] for c in kept], [np.float32(-1.5).item(), np.float32(-2.3).item()])
        self.assertEqual(stats['behind'], 1)
        self.assertEqual(len(filter_frame([(KITTI, frame)], dict(FILTER, front_only=False), Counter())), 3)

    def test_score_range_points_and_cross_model_overlap(self):
        kitti = rows(('Car', .9, 10, 0, 4.5, 2, 0, 80), ('Car', .45, 20, 0, 4.5, 2, 0, 80), ('Car', .8, 70, 0, 4.5, 2, 0, 80),
                     ('Pedestrian', .7, 5, 3, .6, .6, 0, 2), ('Car', .9, 1, 0, 4.5, 2, 0, 80))
        nusc = rows(('truck', .4, 10.1, 0, 5, 2.1, 0.05, 90))
        stats = Counter(); kept = filter_frame([(KITTI, kitti), (NUSC, nusc)], FILTER, stats)
        self.assertEqual([(c['route'], c['label']) for c in kept], [('nuscenes', 'van')])
        self.assertEqual((stats['below_score'], stats['out_of_range'], stats['few_points'], stats['overlap']), (1, 2, 1, 1))
        kept = filter_frame([(KITTI, kitti), (NUSC, nusc)], dict(FILTER, overlap='score'), Counter())
        self.assertEqual([(c['route'], c['label']) for c in kept], [('kitti', 'car')])
        # Kept boxes are the detector's boxes, unchanged.
        self.assertEqual(kept[0]['box'][:3], [10.0, 0.0, 0.0]); self.assertEqual(kept[0]['score'], np.float32(.9).item())


def cand(label, score, x, y, l=4.5, w=2.0, yaw=0.0, route='kitti', tms=0.6):
    return dict(route=route, model=route, priority=0, k=0, native=label, label=label, score=score, box=[x, y, 0, l, w, 1.6, yaw], points=50, track_min_score=tms)


class TrackingTest(unittest.TestCase):
    def setUp(self):
        self.poses = np.repeat(np.eye(4)[None], FRAMES, axis=0)
        for i in range(FRAMES):
            self.poses[i, :3, 3] = [1.0 * i, 0, 0]  # ego drives +x at 10 m/s
        self.times = np.arange(FRAMES) * 0.1
        self.cfg = dict(DEFAULT_SETTINGS['tracking'])

    def test_moving_and_static_objects_keep_their_boxes(self):
        frames = []
        for i in range(FRAMES):
            f = []
            if i != 3:  # one missed frame
                f.append(cand('car', .9 - .01 * i, 20 + 1.5 * i - i, 0, l=4.4 + .02 * i, yaw=.01 * i))  # 15 m/s in the map
            f.append(cand('pedestrian', .7, 8 - i, 4, l=.6, w=.6))  # static in the map
            if i == 5:
                f.append(cand('van', .45, 20 + 1.5 * i - i + .3, 0, l=5.2, route='nuscenes', tms=.4))  # same car, other class
            frames.append(f)
        tracks = link_tracks(frames, self.times, self.poses, self.cfg)
        self.assertEqual(sorted(len(t) for t in tracks), [1, 7, 8])
        car = next(t for t in tracks if len(t) == 7); summary = summarize_track([frames[i][b] for i, b in car], self.cfg)
        self.assertEqual(summary['label'], 'car'); self.assertEqual(summary['motion'], 'dynamic')
        # Size: median of the five highest-score car boxes (frames 0, 1, 2, 4, 5).
        self.assertAlmostEqual(summary['size'][0], 4.44, places=5)
        ped = next(t for t in tracks if len(t) == 8)
        self.assertEqual(summarize_track([frames[i][b] for i, b in ped], self.cfg)['motion'], 'static')

    def test_cross_class_links_one_object_and_votes_its_class(self):
        frames = [[cand('car' if i % 3 else 'van', .8, 10, 0)] for i in range(FRAMES)]
        tracks = link_tracks(frames, self.times, np.repeat(np.eye(4)[None], FRAMES, axis=0), self.cfg)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(summarize_track([frames[i][b] for i, b in tracks[0]], self.cfg)['label'], 'car')
        split = link_tracks(frames, self.times, np.repeat(np.eye(4)[None], FRAMES, axis=0), dict(self.cfg, cross_class=False))
        self.assertEqual(len(split), 2)

    def test_short_and_low_score_tracks_are_dropped(self):
        self.assertIsNone(summarize_track([cand('car', .95, 0, 0)] * 2, self.cfg))
        self.assertEqual(summarize_track([cand('car', .55, 0, 0)] * 5, self.cfg), dict(rejected='low_peak_score'))

    def test_static_pieces_become_one_track(self):
        n = 70; poses = np.repeat(np.eye(4)[None], n, axis=0); times = np.arange(n) * 0.1
        frames = [[] for _ in range(n)]
        for i in [0, 1, 2, 3, 4, 20, 21, 22, 23, 50]:  # a parked car, seen in three pieces
            frames[i].append(cand('car' if i != 21 else 'van', .9, 10 + .05 * (i % 3), 3))
        for i in range(30, 41):  # a car driving through the same place
            frames[i].append(cand('car', .9, 10 + 1.0 * (i - 35), 3))
        for i in range(60, 63):  # a cyclist, short but moving
            frames[i].append(cand('bicycle', .9, 10 + .3 * (i - 60), -3, l=1.8, w=.6))
        for i in range(10):  # a standing pedestrian: not a static class by default
            frames[i].append(cand('pedestrian', .9, 5, 5, l=.6, w=.6))
        tracks = link_tracks(frames, times, poses, self.cfg)
        static, rest = link_static(tracks, frames, times, self.cfg)
        self.assertEqual([(len(obs), pieces) for obs, pieces in static], [(10, 3)])
        self.assertEqual(sorted(len(t) for t in rest), [3, 10, 11])
        info = summarize_track([frames[i][b] for i, b in static[0][0]], self.cfg, static=True)
        self.assertEqual((info['label'], info['motion']), ('car', 'static'))
        # A frame window keeps the far piece apart; it is then too short for a static object.
        static, rest = link_static(tracks, frames, times, dict(self.cfg, static_window_frames=20))
        self.assertEqual([(len(obs), pieces) for obs, pieces in static], [(9, 2)])
        static, _ = link_static(tracks, frames, times, dict(self.cfg, static_classes=['car', 'pedestrian']))
        self.assertEqual(sorted(len(obs) for obs, _ in static), [10, 10])  # the pedestrian stands still too


class FakeAdapter:
    def __init__(self, poses):
        self._tracking_poses = poses; self._tracking_pose_review = np.zeros(len(poses), bool)

    def _load_tracking_odometry(self):
        pass

    def get_tracking_pose_info(self, index):
        return dict(world_frame='map')

    def get_frame_summary(self, index):
        return dict(timestamp=100 + 0.1 * index, lidar_path=None)

    def get_inference_pointcloud_path(self, index):
        return self.clouds.get(index, self.empty)


class FakeRegistry:
    def __init__(self, poses):
        self.adapter = FakeAdapter(poses)

    def get(self, sid):
        return SimpleNamespace(adapter=self.adapter)

    def get_summary(self, sid):
        return SimpleNamespace(name='Scene', total_frames=FRAMES, model_dump=lambda: dict(id=sid, total_frames=FRAMES))


class PipelineServiceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name); self.sid = 'seq'
        self.store = AnnotationStore(str(self.root)); self.scene = self.store.scene(self.sid); self.seq = self.root / 'scenes/seq'
        old = self.seq / 'versions/old'; (old / 'frames').mkdir(parents=True)
        for i in range(FRAMES):
            (old / 'frames' / f'{i:06d}.json').write_text(json.dumps(dict(frame_index=i, annotations=[], annotations_2d=[])))
        (old / 'version.json').write_text(json.dumps(dict(id='old', kind='tracking', status='complete', parent=None)))
        self.scene.update_scene(active_version='old')
        (self.seq / 'history').mkdir(); (self.seq / 'history/studio_history.sqlite').write_bytes(b'history')
        # A camera review of the old version.
        run = self.seq / 'camera_review/review'; (run / 'analysis').mkdir(parents=True)
        (run / 'config.json').write_text(json.dumps(dict(config=dict(run_id='review', input_tracking_run='old', prompts=['car']))))
        (run / 'active_analysis.json').write_text(json.dumps(dict(path='analysis/review.sqlite', status='complete')))
        self.poses = np.repeat(np.eye(4)[None], FRAMES, axis=0)
        registry = FakeRegistry(self.poses); self.adapter = registry.adapter
        self.adapter.empty = self.root / 'empty.npy'; self.adapter.clouds = {}; np.save(self.adapter.empty, np.zeros((0, 4), np.float32))
        self.studio = StudioService(self.store, registry, CameraReviewService(self.store), 'http://worker'); self.studio.snapshot_delay = None
        self.pipeline = PipelineService(self.studio)
        # Raw detections as the detection step stores them: a parked car in every frame, a ghost in two.
        det = self.seq / 'detections/det-1/raw'; det.mkdir(parents=True)
        frame = np.r_[np.arange(FRAMES), [2, 3]]; order = np.argsort(frame, kind='stable')
        boxes = np.array([[15 + .02 * i, 3, -1, 4.2 + .05 * (i % 3), 1.9, 1.5, .1 * i] for i in range(FRAMES)] + [[40, -8, -1, 4.5, 2, 1.6, 0]] * 2, dtype=np.float32)
        np.savez_compressed(det / 'kitti_model.npz', frame=frame[order].astype(np.int32), cls=np.zeros(FRAMES + 2, np.int16), names=np.array(['Car']),
                            score=np.r_[np.full(FRAMES, .9), [.95, .95]].astype(np.float32)[order], box=boxes[order], points=np.full(FRAMES + 2, 60, np.int32))
        self.pipeline._save_state(self.sid, dict(detection='det-1'))
        self.settings = dict(DEFAULT_SETTINGS, detection=dict(routes=[KITTI]))

    def tearDown(self):
        self.tmp.cleanup()

    def write_raw(self, boxes):
        """Raw kitti detections: (frame, x, y, yaw, score)."""
        boxes = sorted(boxes, key=lambda b: b[0])
        np.savez_compressed(self.seq / 'detections/det-1/raw/kitti_model.npz', frame=np.array([b[0] for b in boxes], np.int32),
                            cls=np.zeros(len(boxes), np.int16), names=np.array(['Car']), score=np.array([b[4] for b in boxes], np.float32),
                            box=np.array([[b[1], b[2], -1, 4.2, 1.9, 1.5, b[3]] for b in boxes], np.float32), points=np.full(len(boxes), 60, np.int32))

    def frames(self, run):
        layer = self.seq / 'versions' / run / 'frames'
        return [json.loads((layer / f'{i:06d}.json').read_text())['annotations'] for i in range(FRAMES)]

    def test_static_object_is_pinned_and_filled(self):
        self.write_raw([(i, 15 + .02 * i, 3, .1 * i, .9) for i in range(FRAMES) if i not in (5, 6)])
        cloud = self.root / 'cloud5.npy'; self.adapter.clouds = {5: cloud}
        offsets = np.random.default_rng(0).uniform(-.3, .3, (20, 2))
        np.save(cloud, np.c_[15.06 + offsets[:, 0], 3 + offsets[:, 1], np.full(20, -1.0), np.ones(20)].astype(np.float32))
        result = self.pipeline._track(self.sid, 'trk-1', self.pipeline.validate(self.settings), dict(done=0, total=FRAMES, cancel=False))
        boxes = self.frames('trk-1')
        self.assertEqual(result, dict(run_id='trk-1', tracks=1, boxes=FRAMES - 1))
        self.assertEqual([len(b) for b in boxes], [1, 1, 1, 1, 1, 1, 0, 1])  # filled where LiDAR sees it, not in frame 6
        detected = [b[0] for b in boxes if b and b[0]['source_stage'] == 'detected']
        fill, = [b[0] for b in boxes if b and b[0]['source_stage'] == 'static_fill']
        for b in detected + [fill]:
            # One map pose for every box: the median position and the heading of the medoid box.
            self.assertAlmostEqual(b['center']['x'], 15.05, places=4); self.assertAlmostEqual(b['yaw'], .3, places=5)
            self.assertEqual((b['track_id'], b['motion_state'], b['tracking']['motion_source']), ('T00001', 'static', 'tracking'))
        self.assertEqual([round(b['detection']['original_center']['x'], 4) for b in detected], [round(15 + .02 * i, 4) for i in (0, 1, 2, 3, 4, 7)])
        self.assertEqual((fill['id'], fill['tracking']['point_support']['points']), ('T00001-fill-000005', 20))
        report = json.loads((self.seq / 'versions/trk-1/report.json').read_text())
        self.assertEqual(report['static'], dict(objects=1, boxes=6, linked=0, filled=1, pinned=True))
        # Without pinning and filling the detector's boxes are kept as they are.
        settings = self.pipeline.validate(dict(self.settings, tracking=dict(static_pin=False, static_fill=False)))
        self.pipeline._track(self.sid, 'trk-2', settings, dict(done=0, total=FRAMES, cancel=False))
        self.assertEqual([round(b[0]['center']['x'], 4) if b else None for b in self.frames('trk-2')],
                         [round(15 + .02 * i, 4) if i not in (5, 6) else None for i in range(FRAMES)])
        # The fill window bounds how far from a detection boxes are filled.
        self.write_raw([(i, 15, 3, 0, .9) for i in range(3)]); self.adapter.clouds = {i: cloud for i in range(FRAMES)}
        for run, window, filled in (('trk-3', 2, [3, 4]), ('trk-4', 0, [3, 4, 5, 6, 7])):
            settings = self.pipeline.validate(dict(self.settings, tracking=dict(static_fill_frames=window)))
            self.pipeline._track(self.sid, run, settings, dict(done=0, total=FRAMES, cancel=False))
            self.assertEqual([i for i, b in enumerate(self.frames(run)) if b and b[0]['source_stage'] == 'static_fill'], filled)

    def test_tracking_again_keeps_studio_edits(self):
        car = [(i, 15 + .02 * i, 3, 0, .9) for i in range(FRAMES)]
        moving = [(i, 30 + 1.5 * i, -5, 0, .9) for i in range(FRAMES)]
        self.write_raw(car + moving)
        self.pipeline._track(self.sid, 'trk-1', self.pipeline.validate(self.settings), dict(done=0, total=FRAMES, cancel=False))
        self.pipeline._publish(self.sid, 'trk-1', dict(done=0, total=0, cancel=False))
        first = self.frames('trk-1')
        parked = next(b['track_id'] for b in first[0] if b['motion_state'] == 'static')
        driving = next(b['track_id'] for b in first[0] if b['track_id'] != parked)
        gone = next(b['id'] for b in first[2] if b['track_id'] == parked)
        self.studio.edit(self.sid, dict(kind='edit', label='edit', track_ops=[dict(op='set_size', track_id=driving, size=dict(x=5.0, y=2.0, z=1.6))],
                                        changes=[dict(frame_index=2, ops=[dict(op='delete', id=gone)])]))
        result = self.pipeline._track(self.sid, 'trk-2', self.pipeline.validate(self.settings), dict(done=0, total=FRAMES, cancel=False))
        self.assertEqual(result['tracks'], 2)
        second = self.frames('trk-2')
        kept = [b for f in second for b in f if b['track_id'] == driving]
        self.assertEqual(len(kept), FRAMES); self.assertTrue(all(b['size']['x'] == 5.0 and b['source_model'] == 'manual' for b in kept))
        other = [b for f in second for b in f if b['track_id'] != driving]
        self.assertEqual({b['track_id'] for b in other}, {'T00001' if driving != 'T00001' else 'T00002'})
        self.assertNotIn(gone, {b['id'] for b in other})  # deleted in the Studio, so not tracked again
        self.assertEqual(len(other), FRAMES - 1)
        report = json.loads((self.seq / 'versions/trk-2/report.json').read_text())
        self.assertEqual({k: report['kept'][k] for k in ('tracks', 'boxes', 'deleted', 'covered', 'behind')}, dict(tracks=1, boxes=FRAMES, deleted=1, covered=FRAMES, behind=0))

    def test_track_then_publish_backs_up_and_switches_layer(self):
        job = dict(done=0, total=FRAMES, cancel=False)
        preview = self.pipeline.preview(self.sid, self.settings)
        self.assertEqual(preview['classes'], {'car': FRAMES + 2})
        result = self.pipeline._track(self.sid, 'trk-1', self.pipeline.validate(dict(self.settings, tracking=dict(static_pin=False))), job)
        self.assertEqual((result['tracks'], result['boxes']), (1, FRAMES))  # the two-frame ghost is not a track
        self.assertEqual(self.store._active_layer(self.sid), 'old')  # staged, not shown yet
        layer = self.seq / 'versions/trk-1'
        self.assertEqual(json.loads((layer / 'version.json').read_text())['status'], 'staged')
        snapshot, = layer.glob('tracklist_*.csv')
        self.assertRegex(snapshot.name, r'^tracklist_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.csv$'); self.assertEqual(len(snapshot.read_text().splitlines()), 1 + FRAMES)
        boxes = [json.loads((layer / 'frames' / f'{i:06d}.json').read_text())['annotations'] for i in range(FRAMES)]
        self.assertTrue(all(len(b) == 1 and b[0]['track_id'] == 'T00001' for b in boxes))
        for i, (b,) in enumerate(boxes):
            # Position and heading are the detector's; only the size is the track's.
            self.assertAlmostEqual(b['center']['x'], 15 + .02 * i, places=5); self.assertAlmostEqual(b['yaw'], .1 * i, places=5)
            self.assertAlmostEqual(b['size']['x'], 4.25, places=5); self.assertEqual(b['source_stage'], 'detected')
        self.assertTrue(self.studio._review_bound(self.sid, dict(input_tracking_run='old')))  # still the active layer
        self.pipeline._publish(self.sid, 'trk-1', dict(done=0, total=0, cancel=False))
        self.assertEqual(self.store._active_layer(self.sid), 'trk-1')
        self.assertEqual(json.loads((layer / 'version.json').read_text())['status'], 'complete')
        scene = json.loads((self.seq / 'scene.json').read_text())
        self.assertEqual((scene['active_version'], scene['previous_version']), ('trk-1', 'old'))
        self.assertFalse((self.seq / 'history/studio_history.sqlite').exists())
        archived = list((self.seq / 'history/archive').glob('*_before_trk-1/studio_history.sqlite'))
        self.assertEqual(len(archived), 1)
        backup, = (self.seq / 'backups').glob('*_before_trk-1.zip')
        with zipfile.ZipFile(backup) as z:
            names = set(z.namelist())
        self.assertTrue({'scene.json', 'history/studio_history.sqlite', 'versions/old/version.json', 'versions/old/frames/000000.json'} <= names)
        # The old layer's camera review no longer applies, and nothing falls back to the old layer.
        self.assertIsNone(self.studio._review(self.sid))
        self.assertEqual(self.studio.history(self.sid), [])
        self.assertEqual(len(self.studio.frame_boxes(self.sid, 0)['boxes']), 1)
        self.assertEqual(self.studio.session(self.sid)['layers']['chain'], ['trk-1'])

    def test_csv_export_import_roundtrip(self):
        self.pipeline._track(self.sid, 'trk-1', self.pipeline.validate(self.settings), dict(done=0, total=FRAMES, cancel=False))
        self.pipeline._publish(self.sid, 'trk-1', dict(done=0, total=0, cancel=False))
        name, text = self.pipeline.export_csv(self.sid)
        self.assertRegex(name, r'^Scene_tracklist_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.csv$')
        lines = text.splitlines()
        self.assertEqual(lines[0].split(','), COLUMNS); self.assertEqual(len(lines), 1 + FRAMES)
        first = dict(zip(COLUMNS, lines[1].split(',')))
        self.assertEqual((first['scene'], first['frame_index'], first['track_id'], first['class'], first['source']), ('Scene', '0', 'T00001', 'car', 'detected'))
        self.assertEqual(first['timestamp'], '100.000000')
        # A hand-made box and a motion set by hand survive the round trip.
        edited = text.replace(',detected,kitti-3-', ',manual,kitti-3-').replace(',static,tracking,', ',static,manual,', 1)
        job = self.pipeline.start_import(self.sid, edited, 'mine.csv')
        self.assertEqual((job['kind'], job['boxes'], job['tracks']), ('import', FRAMES, 1))
        for _ in range(200):
            if self.pipeline.jobs[self.sid]['status'] != 'running':
                break
            import time; time.sleep(0.05)
        self.assertEqual(self.pipeline.jobs[self.sid]['status'], 'done', self.pipeline.jobs[self.sid].get('error'))
        run = job['run_id']
        self.assertTrue(run.endswith('_csv-import')); self.assertEqual(self.store._active_layer(self.sid), run)
        self.assertEqual(len(list((self.seq / 'versions' / run).glob('tracklist_*.csv'))), 1)
        self.assertEqual(self.pipeline._state(self.sid)['published'][-1]['file'], 'mine.csv')
        back = {b['id']: b for i in range(FRAMES) for b in self.studio.frame_boxes(self.sid, i)['boxes']}
        before = {b['id']: b for i in range(FRAMES) for b in json.loads((self.seq / f'versions/trk-1/frames/{i:06d}.json').read_text())['annotations']}
        self.assertEqual(set(back), set(before))
        for k, b in before.items():
            for axis in 'xyz':
                self.assertAlmostEqual(back[k]['center'][axis], b['center'][axis], places=4)
                self.assertAlmostEqual(back[k]['size'][axis], b['size'][axis], places=4)
            self.assertAlmostEqual(back[k]['yaw'], b['yaw'], places=6); self.assertEqual(back[k]['track_id'], 'T00001')
            self.assertIsNotNone(back[k]['world_center'])
        self.assertEqual(back['kitti-3-0']['source_stage'], 'manual'); self.assertEqual(back['kitti-3-0']['source_model'], 'manual')
        self.assertEqual(self.studio.index(self.sid).tracks()['T00001']['motion_source'], 'manual')
        # The replaced version was backed up again.
        self.assertEqual(len(list((self.seq / 'backups').glob(f'*_before_{run}.zip'))), 1)

    def test_csv_import_checks(self):
        times = [100 + 0.1 * i for i in range(FRAMES)]
        head = 'frame_index,track_id,class,x,y,z,length,width,height,yaw'
        table = lambda *rows: '\n'.join(rows) + '\n'
        frames, stats = parse_csv(table(head, '0,A,Car,10,0,-1,4,2,1.5,0.1', '1,A,vehicle,11,0,-1,4,2,1.5,0.1'), 'Scene', times)
        self.assertEqual((stats['boxes'], stats['tracks'], frames[0][0]['class_name'], frames[1][0]['class_name']), (2, 1, 'car', 'car'))
        self.assertEqual((frames[0][0]['source_stage'], frames[0][0]['score'], frames[0][0]['id']), ('manual', 1.0, 'A-000000'))
        frames, _ = parse_csv(table(head + ',motion,motion_source,source', '0,A,car,10,0,-1,4,2,1.5,0.1,static,tracking,static_fill'), 'Scene', times)
        self.assertEqual((frames[0][0]['source_stage'], frames[0][0]['tracking']['motion_source']), ('static_fill', 'tracking'))
        bad = {
            'missing column': table('frame_index,track_id,class,x,y,z', '0,A,car,1,2,3'),
            'unknown class': table(head, '0,A,tank,10,0,-1,4,2,1.5,0'),
            'two boxes': table(head, '0,A,car,10,0,-1,4,2,1.5,0', '0,A,car,12,0,-1,4,2,1.5,0'),
            'frame range': table(head, f'{FRAMES},A,car,10,0,-1,4,2,1.5,0'),
            'size': table(head, '0,A,car,10,0,-1,0,2,1.5,0'),
            'number': table(head, '0,A,car,ten,0,-1,4,2,1.5,0'),
            'scene': table('scene,' + head, 'Scene9,0,A,car,10,0,-1,4,2,1.5,0'),
            'timestamp': table('timestamp,' + head, '105.0,0,A,car,10,0,-1,4,2,1.5,0'),
            'empty': table(head),
        }
        for label, text in bad.items():
            with self.assertRaises(ValueError, msg=label):
                parse_csv(text, 'Scene', times)

    def test_settings_are_validated_and_kept(self):
        saved = self.pipeline.save_settings(self.sid, dict(self.settings, tracking=dict(min_frames=999, association_m='1.5', static_classes=['car', 'tank', 'bus']),
                                                             filter=dict(overlap='x')))
        self.assertEqual((saved['tracking']['min_frames'], saved['tracking']['association_m'], saved['filter']['overlap']), (100, 1.5, 'priority'))
        self.assertEqual(saved['tracking']['static_classes'], ['car', 'bus'])
        self.assertEqual(self.pipeline.settings(self.sid)['tracking']['min_frames'], 100)
        with self.assertRaises(ValueError):
            self.pipeline.validate(dict(detection=dict(routes=[dict(KITTI, classes={'Car': 'tank'})])))


if __name__ == '__main__':
    unittest.main()
