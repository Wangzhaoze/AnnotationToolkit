import json, tempfile, unittest, zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.services.annotation_store import AnnotationStore
from app.services.camera_review import CameraReviewService
from app.services.studio import StudioService
from app.services.studio_pipeline import DEFAULT_SETTINGS, PipelineService, bev_overlap, filter_frame, link_tracks, summarize_track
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


class FakeAdapter:
    def __init__(self, poses):
        self._tracking_poses = poses; self._tracking_pose_review = np.zeros(len(poses), bool)

    def _load_tracking_odometry(self):
        pass

    def get_tracking_pose_info(self, index):
        return dict(world_frame='map')

    def get_frame_summary(self, index):
        return dict(timestamp=100 + 0.1 * index, lidar_path=None)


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
        self.store = AnnotationStore(str(self.root / 'annotations'))
        old = self.root / 'annotations/seq/tracking_runs/old'; (old / 'frames').mkdir(parents=True)
        for i in range(FRAMES):
            (old / 'frames' / f'{i:06d}.json').write_text(json.dumps(dict(frame_index=i, annotations=[], annotations_2d=[])))
        (old / 'run.json').write_text(json.dumps(dict(run_id='old', status='complete')))
        (self.root / 'annotations/seq/active_layer.json').write_text(json.dumps(dict(run_id='old')))
        (self.root / 'annotations/seq/studio').mkdir(); (self.root / 'annotations/seq/studio/history.sqlite').write_bytes(b'history')
        # A camera review of the old layer.
        run = self.root / 'camera_review_runs/seq/review'; (run / 'analysis').mkdir(parents=True)
        (run / 'config.json').write_text(json.dumps(dict(config=dict(run_id='review', input_tracking_run='old', prompts=['car']))))
        (run / 'active_analysis.json').write_text(json.dumps(dict(path='analysis/review.sqlite', status='complete')))
        self.poses = np.repeat(np.eye(4)[None], FRAMES, axis=0)
        self.studio = StudioService(self.store, FakeRegistry(self.poses), CameraReviewService(self.store), 'http://worker')
        self.pipeline = PipelineService(self.studio)
        # Raw detections as the detection step stores them: a parked car in every frame, a ghost in two.
        det = self.root / 'detection_runs/Scene/det-1/raw'; det.mkdir(parents=True)
        frame = np.r_[np.arange(FRAMES), [2, 3]]; order = np.argsort(frame, kind='stable')
        boxes = np.array([[15 + .02 * i, 3, -1, 4.2 + .05 * (i % 3), 1.9, 1.5, .1 * i] for i in range(FRAMES)] + [[40, -8, -1, 4.5, 2, 1.6, 0]] * 2, dtype=np.float32)
        np.savez_compressed(det / 'kitti_model.npz', frame=frame[order].astype(np.int32), cls=np.zeros(FRAMES + 2, np.int16), names=np.array(['Car']),
                            score=np.r_[np.full(FRAMES, .9), [.95, .95]].astype(np.float32)[order], box=boxes[order], points=np.full(FRAMES + 2, 60, np.int32))
        self.pipeline._save_state(self.sid, dict(detection='det-1'))
        self.settings = dict(DEFAULT_SETTINGS, detection=dict(routes=[KITTI]))

    def tearDown(self):
        self.tmp.cleanup()

    def test_track_then_publish_backs_up_and_switches_layer(self):
        job = dict(done=0, total=FRAMES, cancel=False)
        preview = self.pipeline.preview(self.sid, self.settings)
        self.assertEqual(preview['classes'], {'car': FRAMES + 2})
        result = self.pipeline._track(self.sid, 'trk-1', self.pipeline.validate(self.settings), job)
        self.assertEqual((result['tracks'], result['boxes']), (1, FRAMES))  # the two-frame ghost is not a track
        self.assertEqual(self.store._active_layer(self.sid), 'old')  # staged, not shown yet
        layer = self.root / 'annotations/seq/tracking_runs/trk-1'
        boxes = [json.loads((layer / 'frames' / f'{i:06d}.json').read_text())['annotations'] for i in range(FRAMES)]
        self.assertTrue(all(len(b) == 1 and b[0]['track_id'] == 'T00001' for b in boxes))
        for i, (b,) in enumerate(boxes):
            # Position and heading are the detector's; only the size is the track's.
            self.assertAlmostEqual(b['center']['x'], 15 + .02 * i, places=5); self.assertAlmostEqual(b['yaw'], .1 * i, places=5)
            self.assertAlmostEqual(b['size']['x'], 4.25, places=5); self.assertEqual(b['source_stage'], 'detected')
        self.assertTrue(self.studio._review_bound(self.sid, dict(input_tracking_run='old')))  # still the active layer
        self.pipeline._publish(self.sid, 'trk-1', dict(done=0, total=0, cancel=False))
        self.assertEqual(self.store._active_layer(self.sid), 'trk-1')
        self.assertEqual(json.loads((layer / 'run.json').read_text())['status'], 'complete')
        self.assertFalse((self.root / 'annotations/seq/studio').exists())
        archived = list((self.root / 'annotations/seq/studio_archive').glob('before_trk-1_*/history.sqlite'))
        self.assertEqual(len(archived), 1)
        backup, = (self.root / 'backups').glob('Scene_before_trk-1_*.zip')
        with zipfile.ZipFile(backup) as z:
            names = set(z.namelist())
        self.assertTrue({'active_layer.json', 'studio/history.sqlite', 'tracking_runs/old/run.json', 'tracking_runs/old/frames/000000.json'} <= names)
        # The old layer's camera review no longer applies, and nothing falls back to the old layer.
        self.assertIsNone(self.studio._review(self.sid))
        self.assertEqual(self.studio.history(self.sid), [])
        self.assertEqual(len(self.studio.frame_boxes(self.sid, 0)['boxes']), 1)
        self.assertEqual(self.studio.session(self.sid)['layers']['chain'], ['trk-1'])

    def test_csv_export_import_roundtrip(self):
        self.pipeline._track(self.sid, 'trk-1', self.pipeline.validate(self.settings), dict(done=0, total=FRAMES, cancel=False))
        self.pipeline._publish(self.sid, 'trk-1', dict(done=0, total=0, cancel=False))
        name, text = self.pipeline.export_csv(self.sid)
        self.assertTrue(name.startswith('Scene_tracklist_') and name.endswith('.csv'))
        lines = text.splitlines()
        self.assertEqual(lines[0].split(','), COLUMNS); self.assertEqual(len(lines), 1 + FRAMES)
        first = dict(zip(COLUMNS, lines[1].split(',')))
        self.assertEqual((first['scene'], first['frame_index'], first['track_id'], first['class'], first['source']), ('Scene', '0', 'T00001', 'car', 'detected'))
        self.assertEqual(first['timestamp'], '100.000000')
        # A hand-made box and a motion set by hand survive the round trip.
        edited = text.replace(',detected,kitti-3-', ',manual,kitti-3-').replace(',static,,', ',static,manual,', 1)
        job = self.pipeline.start_import(self.sid, edited, 'mine.csv')
        self.assertEqual((job['kind'], job['boxes'], job['tracks']), ('import', FRAMES, 1))
        for _ in range(200):
            if self.pipeline.jobs[self.sid]['status'] != 'running':
                break
            import time; time.sleep(0.05)
        self.assertEqual(self.pipeline.jobs[self.sid]['status'], 'done', self.pipeline.jobs[self.sid].get('error'))
        run = job['run_id']
        self.assertTrue(run.startswith('csv-')); self.assertEqual(self.store._active_layer(self.sid), run)
        self.assertEqual(self.pipeline._state(self.sid)['published'][-1]['file'], 'mine.csv')
        back = {b['id']: b for i in range(FRAMES) for b in self.studio.frame_boxes(self.sid, i)['boxes']}
        before = {b['id']: b for i in range(FRAMES) for b in json.loads((self.root / f'annotations/seq/tracking_runs/trk-1/frames/{i:06d}.json').read_text())['annotations']}
        self.assertEqual(set(back), set(before))
        for k, b in before.items():
            for axis in 'xyz':
                self.assertAlmostEqual(back[k]['center'][axis], b['center'][axis], places=4)
                self.assertAlmostEqual(back[k]['size'][axis], b['size'][axis], places=4)
            self.assertAlmostEqual(back[k]['yaw'], b['yaw'], places=6); self.assertEqual(back[k]['track_id'], 'T00001')
            self.assertIsNotNone(back[k]['world_center'])
        self.assertEqual(back['kitti-3-0']['source_stage'], 'manual'); self.assertEqual(back['kitti-3-0']['source_model'], 'manual')
        self.assertEqual(self.studio.index(self.sid).tracks()['T00001']['motion_source'], 'manual')
        # The replaced layer was backed up again.
        self.assertEqual(len(list((self.root / 'backups').glob(f'Scene_before_{run}_*.zip'))), 1)

    def test_csv_import_checks(self):
        times = [100 + 0.1 * i for i in range(FRAMES)]
        head = 'frame_index,track_id,class,x,y,z,length,width,height,yaw'
        table = lambda *rows: '\n'.join(rows) + '\n'
        frames, stats = parse_csv(table(head, '0,A,Car,10,0,-1,4,2,1.5,0.1', '1,A,vehicle,11,0,-1,4,2,1.5,0.1'), 'Scene', times)
        self.assertEqual((stats['boxes'], stats['tracks'], frames[0][0]['class_name'], frames[1][0]['class_name']), (2, 1, 'car', 'car'))
        self.assertEqual((frames[0][0]['source_stage'], frames[0][0]['score'], frames[0][0]['id']), ('manual', 1.0, 'A-000000'))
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
        saved = self.pipeline.save_settings(self.sid, dict(self.settings, tracking=dict(min_frames=999, association_m='1.5'), filter=dict(overlap='x')))
        self.assertEqual((saved['tracking']['min_frames'], saved['tracking']['association_m'], saved['filter']['overlap']), (100, 1.5, 'priority'))
        self.assertEqual(self.pipeline.settings(self.sid)['tracking']['min_frames'], 100)
        with self.assertRaises(ValueError):
            self.pipeline.validate(dict(detection=dict(routes=[dict(KITTI, classes={'Car': 'tank'})])))


if __name__ == '__main__':
    unittest.main()
