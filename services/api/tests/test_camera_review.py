import base64,copy,json,sqlite3,tempfile,unittest,zlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from app.services.camera_review_geometry import FrameReview,fingerprint
from app.services.camera_review import CameraReviewService,ReviewConflict
from app.services.annotation_store import AnnotationStore

def box(i=0):return dict(id=f'b{i}',class_name='car',score=.9,center=dict(x=12,y=0,z=0),size=dict(x=4,y=2,z=2),yaw=0,source_stage='detected',source_model='test detector',track_id='T1')
def data(mask_class='car',with_mask=True):
    rng=np.random.default_rng(4);points=np.column_stack([np.full(160,10.),rng.uniform(-.8,.8,160),rng.uniform(-.7,.7,160)])
    cal=dict(camera_rgb_lidar_to_camera=[[0,-1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]],camera_rgb_intrinsics={'K':[[100,0,80],[0,100,60],[0,0,1]]})
    mask=np.zeros((120,160),bool);mask[48:73,68:93]=True;encoded=dict(mask_shape=[120,160],mask_encoding='packed_bits_zlib_base64',mask_data=base64.b64encode(zlib.compress(np.packbits(mask).tobytes())).decode())
    a=dict(id='mask',class_name=mask_class,score=.96,bbox_2d=dict(x1=68,y1=48,x2=93,y2=73),inference=encoded,source_model='camera')
    return points,cal,dict(image_size=[160,120],annotations=[a] if with_mask else []),dict(fov_margin_px=12,min_projected_area_px=350,min_visible_points=8,max_review_distance_m=45,min_review_distance_m=4,prompts=['car','person','van','bus','truck','motorcycle','bicycle'])

class GeometryReviewTest(unittest.TestCase):
    def test_same_class_mask_and_points_support_a_box(self):
        f=FrameReview(*data());r=f.evaluate_box(box());self.assertEqual(r['category'],'supported');self.assertAlmostEqual(r['metrics']['point_in_instance_mask_ratio'],1)
    def test_absent_camera_detection_is_not_a_false_positive_verdict(self):
        f=FrameReview(*data(with_mask=False));r=f.evaluate_box(box());self.assertEqual(r['category'],'uncertain');self.assertIn('camera_no_matching_instance',r['reasons'])
    def test_same_geometry_different_class_is_a_class_issue(self):
        r=FrameReview(*data(mask_class='van')).evaluate_box(box());self.assertEqual(r['category'],'problem');self.assertIn('class_mismatch',r['issue_types'])
    def test_fov_clipping_and_range_are_not_confirmed_errors(self):
        b=box();b['center']['y']=6;r=FrameReview(*data()).evaluate_box(b);self.assertEqual(r['category'],'uncertain');self.assertIn('outside_good_camera_fov',r['reasons'])
    def test_depth_test_rejects_background_points(self):
        p,c,s,g=data();front=p.copy();front[:,0]=5;f=FrameReview(np.concatenate([p,front]),c,s,g);self.assertLess(np.count_nonzero(f.visible[:len(p)]),len(p)//2)
    def test_missing_box_requires_real_depth_and_preserves_map_height(self):
        p,c,s,g=data();f=FrameReview(p,c,s,g);T=np.eye(4);T[2,3]=4;r=f.missing_candidates([],T);self.assertEqual(len(r),1);self.assertAlmostEqual(r[0]['candidate_world_center']['z'],r[0]['candidate_box']['center']['z']+4)
        self.assertTrue(r[0]['candidate_box']['needs_manual_adjustment']);self.assertEqual(f.missing_candidates([box()],T),[])
    def test_flat_road_does_not_create_a_missing_car_box(self):
        p,c,s,g=data();p[:,2]=0;self.assertEqual(FrameReview(p,c,s,g).missing_candidates([],np.eye(4)),[])
    def cycle_data(self,include_rider):
        p,c,s,g=data(mask_class='bicycle');cycle=s['annotations'][0];cycle['bbox_2d']=dict(x1=68,y1=60,x2=93,y2=73)
        m=np.zeros((120,160),bool);m[60:73,68:93]=True;cycle['inference']['mask_data']=base64.b64encode(zlib.compress(np.packbits(m).tobytes())).decode()
        if include_rider:
            rider=copy.deepcopy(cycle);rider.update(id='rider',class_name='person',bbox_2d=dict(x1=68,y1=48,x2=93,y2=65));m[:]=False;m[48:65,68:93]=True
            rider['inference']['mask_data']=base64.b64encode(zlib.compress(np.packbits(m).tobytes())).decode();s['annotations'].append(rider)
        return p,c,s,g
    def test_cycle_and_depth_consistent_rider_support_the_full_cyclist_box(self):
        f=FrameReview(*self.cycle_data(True));b=box();b['class_name']='bicycle';r=f.evaluate_box(b)
        self.assertEqual(r['category'],'supported');self.assertEqual(r['metrics']['rider_instance_id'],'rider')
        self.assertGreater(f.objects[0]['mask'].sum(),f.raw_objects[0]['mask'].sum())
        missing=f.missing_candidates([],np.eye(4));self.assertEqual(len(missing),1);self.assertEqual(missing[0]['class_name'],'bicycle')
    def test_bicycle_only_mask_cannot_prove_a_full_cyclist_box_is_oversized(self):
        f=FrameReview(*self.cycle_data(False));b=box();b['class_name']='bicycle';r=f.evaluate_box(b)
        self.assertNotIn('oversized_box',r['issue_types']);self.assertNotIn('box_mask_misalignment',r['issue_types'])

class ReviewActionsTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.store=AnnotationStore(str(self.root));self.sid='seq';self.base=self.root/'scenes/seq/versions/base';self.base.joinpath('frames').mkdir(parents=True)
        self.poses=np.repeat(np.eye(4)[None],2,axis=0);self.poses[1,:3,:3]=Rotation.from_euler('xyz',[.1,.05,.2]).as_matrix();self.poses[1,:3,3]=[1,2,3];np.savez(self.root/'poses.npz',T_map_from_lidar=self.poses)
        self.rows=[]
        for i in range(2):
            b=box(i);payload=dict(frame_index=i,annotations=[b],annotations_2d=[]);(self.base/'frames'/f'{i:06d}.json').write_text(json.dumps(payload));self.rows.append(dict(id=f'issue{i}',frame_index=i,annotation_id=b['id'],track_id='T1',class_name='car',category='problem',issue_types=['class_mismatch'],annotation_hash=fingerprint(b),annotation=b,metrics={'good_view':True},reasons=[]))
        (self.base/'version.json').write_text(json.dumps({'id':'base','kind':'tracking','status':'complete','parent':None}));self.store.scene(self.sid).update_scene(active_version='base')
        self.run=self.root/'scenes/seq/camera_review/review';self.run.joinpath('analysis/a').mkdir(parents=True)
        cfg=dict(run_id='review',input_tracking_run='base',poses='poses.npz',prompts=['car','person','bicycle','bus','van','motorcycle','truck'])
        (self.run/'config.json').write_text(json.dumps({'config':cfg}));(self.run/'active_analysis.json').write_text(json.dumps({'path':'analysis/a/review.sqlite','status':'complete'}))
        db=sqlite3.connect(self.run/'analysis/a/review.sqlite');db.executescript('CREATE TABLE issues(id TEXT PRIMARY KEY,frame_index INTEGER,track_id TEXT,class_name TEXT,category TEXT,issue_type TEXT,payload TEXT);CREATE TABLE tracks(track_id TEXT PRIMARY KEY,category TEXT,good_views INTEGER,payload TEXT);')
        for r in self.rows:db.execute('INSERT INTO issues VALUES(?,?,?,?,?,?,?)',(r['id'],r['frame_index'],r['track_id'],'car','problem','class_mismatch',json.dumps(r)))
        db.commit();db.close();self.service=CameraReviewService(self.store);self.before=[(self.base/'frames'/f'{i:06d}.json').read_bytes() for i in range(2)]
    def tearDown(self):self.tmp.cleanup()
    def assert_originals(self):
        for i in range(2):self.assertEqual((self.base/'frames'/f'{i:06d}.json').read_bytes(),self.before[i])
    def test_unconfirmed_delete_does_nothing(self):
        with self.assertRaises(ValueError):self.service.action(self.sid,'issue0',dict(action='delete_box'))
        self.assertEqual(self.store._active_layer(self.sid),'base');self.assert_originals()
    def test_native_3d_editor_is_prepared_in_a_separate_child_layer(self):
        result=self.service.prepare_manual_edit(self.sid);self.assertTrue(result['layer_id'].endswith('_camera-review'))
        self.assertEqual(self.service.prepare_manual_edit(self.sid)['layer_id'],result['layer_id']);self.assertEqual(self.store.scene(self.sid).read_version(result['layer_id'])['parent'],'base')
        self.assertEqual(len(self.store.get_annotations(self.sid,0)),1);self.assert_originals()
    def test_delete_box_and_undo_use_an_isolated_edit_layer(self):
        r=self.service.action(self.sid,'issue0',dict(action='delete_box',confirmed=True));self.assertEqual(self.store.get_annotations(self.sid,0),[])
        self.assertTrue(self.store._active_layer(self.sid).endswith('_camera-review'));self.assert_originals()
        self.service.undo(self.sid,r['action_id'],True);self.assertEqual(self.store.get_annotations(self.sid,0)[0].id,'b0');self.assert_originals()
    def test_whole_track_delete_and_undo(self):
        r=self.service.action(self.sid,'issue0',dict(action='delete_track',scope='track',confirmed=True));self.assertEqual(r['changed_frames'],2)
        self.assertTrue(all(not self.store.get_annotations(self.sid,i) for i in range(2)));self.service.undo(self.sid,r['action_id'],True)
        self.assertTrue(all(len(self.store.get_annotations(self.sid,i))==1 for i in range(2)));self.assert_originals()
    def test_manual_correction_updates_full_se3_and_propagates_only_size_class(self):
        edit=dict(class_name='van',center=dict(x=13,y=1,z=.3),size=dict(x=6,y=2.4,z=2.8),yaw=.2)
        r=self.service.action(self.sid,'issue0',dict(action='correct_box',box=edit,propagate_size=True,confirmed=True));self.assertEqual(r['changed_frames'],2)
        a=self.store.get_annotations(self.sid,1)[0].model_dump();self.assertEqual(a['center']['x'],12);self.assertEqual(a['size'],edit['size']);self.assertTrue(a['track_locked'])
        np.testing.assert_allclose(list(a['world_center'].values()),self.poses[1,:3,:3]@np.array([12,0,0])+self.poses[1,:3,3]);self.assert_originals()
    def test_stale_box_cannot_be_silently_deleted(self):
        path=self.base/'frames/000000.json';p=json.loads(path.read_text());p['annotations'][0]['center']['x']=15;path.write_text(json.dumps(p))
        with self.assertRaises(ReviewConflict):self.service.action(self.sid,'issue0',dict(action='delete_box',confirmed=True))
    def test_ignore_and_accept_have_undo_and_keep_original_geometry(self):
        r=self.service.action(self.sid,'issue0',dict(action='ignore'));self.assertEqual(self.service.issue(self.sid,'issue0')[0]['review_status'],'ignored');self.service.undo(self.sid,r['action_id'],True)
        r=self.service.action(self.sid,'issue0',dict(action='accept'));b=self.store.get_annotations(self.sid,0)[0];self.assertEqual(b.center.x,12);self.assertEqual(b.tracking['review_status'],'manual_accepted');self.assert_originals()
        self.service.undo(self.sid,r['action_id'],True);self.assertIsNone(self.store.get_annotations(self.sid,0)[0].tracking)
    def test_undo_will_not_overwrite_newer_review_decisions(self):
        a=self.service.action(self.sid,'issue0',dict(action='ignore'));self.service.action(self.sid,'issue0',dict(action='accept'))
        with self.assertRaises(ReviewConflict):self.service.undo(self.sid,a['action_id'],True)
    def test_undo_will_not_overwrite_newer_geometry(self):
        a=self.service.action(self.sid,'issue0',dict(action='correct_box',box={'center':dict(x=13,y=0,z=0)},confirmed=True));p=self.store._read_frame_payload(self.sid,0);p['annotations'][0]['center']['x']=14;self.service._write_frame(self.sid,0,p)
        with self.assertRaises(ReviewConflict):self.service.undo(self.sid,a['action_id'],True)
    def test_incomplete_analysis_disables_annotation_actions(self):
        (self.run/'active_analysis.json').write_text(json.dumps({'path':'analysis/a/review.sqlite','status':'running'}))
        with self.assertRaises(ReviewConflict):self.service.action(self.sid,'issue0',dict(action='ignore'))
    def test_add_missing_box_creates_manual_track_and_can_be_undone(self):
        hint=dict(class_name='person',center=dict(x=20,y=1,z=.4),size=dict(x=.7,y=.7,z=1.7),yaw=0)
        row=dict(id='missing',frame_index=0,annotation_id=None,track_id=None,class_name='person',category='problem',issue_types=['missing_3d_candidate'],candidate_box=hint,metrics={'camera_score':.94},reasons=[])
        db=sqlite3.connect(self.run/'analysis/a/review.sqlite');db.execute('INSERT INTO issues VALUES(?,?,?,?,?,?,?)',('missing',0,None,'person','problem','missing_3d_candidate',json.dumps(row)));db.commit();db.close()
        with self.assertRaisesRegex(ValueError,'already contains that track ID'):
            self.service.action(self.sid,'missing',dict(action='add_box',box=hint,track_id='T1',confirmed=True))
        self.assertEqual(len(self.store.get_annotations(self.sid,0)),1)
        r=self.service.action(self.sid,'missing',dict(action='add_box',box=hint,confirmed=True));boxes=self.store.get_annotations(self.sid,0);self.assertEqual(len(boxes),2)
        added=next(b for b in boxes if b.id==r['annotation_id']);self.assertEqual(added.class_name,'pedestrian');self.assertTrue(added.track_id.startswith('MAN-'))
        self.assertEqual(self.service.issue(self.sid,'missing')[0]['annotation_id'],added.id)
        self.service.undo(self.sid,r['action_id'],True);self.assertEqual(len(self.store.get_annotations(self.sid,0)),1);self.assert_originals()
    def test_recheck_uses_an_overlay_and_does_not_mutate_analysis_snapshot(self):
        self.service.frame_review=lambda sid,index:(FrameReview(*data()),{})
        result=self.service.recheck(self.sid,'issue0');self.assertEqual(result['category'],'supported')
        self.assertEqual(self.service.issues(self.sid,category='supported')['total'],1)
        db=sqlite3.connect(self.run/'analysis/a/review.sqlite');self.assertEqual(db.execute('SELECT category FROM issues WHERE id=?',('issue0',)).fetchone()[0],'problem');db.close()

if __name__=='__main__':unittest.main()
