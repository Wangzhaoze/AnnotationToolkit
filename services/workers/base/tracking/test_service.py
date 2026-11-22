"""Offline annotation behavior: ego motion, future evidence and no ghost fills."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from tracking.offline import OfflineLidarTracker,oriented_iou


def box(i,p=(15,3,1),size=(4,1.8,1.6),score=.9):
    return dict(id=f'det-{i}',class_name='Vehicle',score=score,center=dict(zip('xyz',p)),size=dict(zip('xyz',size)),yaw=0.,source_model='detector',source_stage='detected')


def frames(n,observed=None):
    return [dict(frame_index=i,timestamp=i*.1,annotations=[box(i)] if observed is None or i in observed else [],ego_pose=np.eye(4).tolist(),world_frame='test_map') for i in range(n)]


def evidence(frame,row):return dict(points=50,extent=[3,1,1])


def run(fs,**kwargs):return OfflineLidarTracker().run(fs,support_provider=evidence,**kwargs)


class OfflineTrackingTest(unittest.TestCase):
    def test_strict_input_score_gate(self):
        f=frames(15)
        for row in f:row['annotations'].append(box(str(row['frame_index'])+'-half',(22,5,1),score=.5))
        result,report=run(f)
        self.assertEqual(report['counts']['below_score_gate'],15)
        self.assertTrue(all(a['score']>.5 for row in result for a in row['annotations']))

    def test_full_se3_ego_motion_and_fixed_dimensions(self):
        f=frames(20);world=np.array([15,3,1.]);Rw=Rotation.from_euler('xyz',[.03,-.02,.3]).as_matrix()
        for i,row in enumerate(f):
            T=np.eye(4);T[:3,:3]=Rotation.from_euler('xyz',[.02*np.sin(i/4),.01*i,.02*i]).as_matrix();T[:3,3]=[i*.4,i*.01,.2*np.sin(i/3)]
            row['ego_pose']=T.tolist();p=T[:3,:3].T@(world-T[:3,3]);b=box(i,p,size=(4+.03*np.sin(i),1.8,1.6));rpy=Rotation.from_matrix(T[:3,:3].T@Rw).as_euler('xyz');b.update(roll=rpy[0],pitch=rpy[1],yaw=rpy[2]);row['annotations']=[b]
        result,report=run(f)
        self.assertEqual(len(report['tracks']),1);self.assertEqual(report['tracks'][0]['motion_state'],'static')
        sizes=[list(row['annotations'][0]['size'].values()) for row in result]
        np.testing.assert_allclose(sizes,np.repeat([sizes[0]],len(sizes),axis=0))
        for row in result:np.testing.assert_allclose(list(row['annotations'][0]['world_center'].values()),world,atol=1e-7)

    def test_future_static_observation_backfills_earlier_frame(self):
        result,report=run(frames(30,set(range(10,25))))
        early=result[0]['annotations'][0]
        self.assertEqual(early['tracking']['origin'],'backfill');self.assertEqual(early['source_stage'],'predicted')
        self.assertFalse(early['tracking']['score_is_detection'])
        self.assertEqual(early['track_id'],result[20]['annotations'][0]['track_id'])

    def test_three_frame_real_vehicle_survives_with_dense_geometry(self):
        f=frames(25,{10,11,13})
        for row in f:
            for b in row['annotations']:b['score']=.78
        result,report=run(f)
        self.assertEqual(len(report['tracks']),1)
        self.assertTrue(result[5]['annotations'])
        self.assertEqual(result[5]['annotations'][0]['motion_state'],'uncertain')
        self.assertIsNone(result[5]['annotations'][0]['world_velocity'])
        self.assertIn('static_anchor_hypothesis_motion_unresolved',result[5]['annotations'][0]['tracking']['review_reasons'])

    def test_lidar_occlusion_prevents_synthetic_ghost(self):
        f=frames(30,set(range(10,25)))
        result,report=OfflineLidarTracker().run(f,support_provider=lambda frame,row:dict(points=0 if frame['frame_index']==5 else 50,extent=[3,1,1]))
        self.assertEqual(result[5]['annotations'],[]);self.assertTrue(result[4]['annotations'])

    def test_extreme_dimension_outlier_is_not_track_shape(self):
        f=frames(25);f[10]['annotations'][0]['size']['x']=17
        result,report=run(f)
        self.assertTrue(all(abs(a['size']['x']-4)<1e-8 for row in result for a in row['annotations']))
        self.assertTrue(any(r.get('id')=='det-10' for r in report['rejections']))

    def test_offline_tracklet_join_and_gap_fill(self):
        result,report=run(frames(40,set(range(10))|set(range(25,40))))
        self.assertEqual(len(report['tracks']),1)
        self.assertEqual(result[17]['annotations'][0]['source_stage'],'interpolated')
        self.assertEqual(result[0]['annotations'][0]['track_id'],result[-1]['annotations'][0]['track_id'])

    def test_parallel_dynamic_objects_keep_distinct_ids(self):
        f=frames(40)
        for i,row in enumerate(f):row['annotations']=[box(f'{i}-a',(10+.2*i,2,1)),box(f'{i}-b',(20-.2*i,-2,1))]
        result,report=run(f)
        ids0=[a['track_id'] for a in result[0]['annotations']]
        self.assertEqual(len(set(ids0)),2)
        for row in result:self.assertEqual({a['track_id'] for a in row['annotations']},set(ids0))
        self.assertTrue(all(t['motion_state']=='dynamic' for t in report['tracks']))

    def test_missing_pose_fails_and_run_is_deterministic(self):
        f=frames(15);a,_=run(f);b,_=run(f);self.assertEqual(a,b)
        f[4]['ego_pose']=None
        with self.assertRaisesRegex(ValueError,'SE3'):run(f)

    def test_identical_box_iou(self):
        self.assertAlmostEqual(oriented_iou(np.zeros(3),np.eye(3),np.ones(3),np.zeros(3),np.eye(3),np.ones(3)),1.)

    def test_partial_range_id_namespace_does_not_reuse_full_scene_ids(self):
        whole,_=run(frames(15));partial,_=run(frames(15),config={'track_id_prefix':'F10-24-'})
        self.assertEqual(whole[0]['annotations'][0]['track_id'],'L00001')
        self.assertEqual(partial[0]['annotations'][0]['track_id'],'F10-24-L00001')


if __name__=='__main__':unittest.main()
