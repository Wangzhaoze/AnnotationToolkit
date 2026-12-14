import json,tempfile,unittest
import numpy as np
from pathlib import Path
from app.models import Box3D,SequenceSummary,UpdateAnnotationRequest
from app.services.annotation_store import AnnotationStore


def summary(sid,name='Scene'):
    return SequenceSummary(id=sid,name=name,class_names=['Vehicle'],total_frames=2,fps=10.0)


class TrackingLayerTest(unittest.TestCase):
    def test_staging_activation_and_manual_edits_preserve_raw(self):
        with tempfile.TemporaryDirectory() as directory:
            store=AnnotationStore(directory);sid='test-sequence';store.initialize_sequence(summary(sid))
            scene=store.scene(sid);base=scene.read_scene()['base_version']
            self.assertEqual(scene.root,Path(directory)/'scenes'/'Scene');self.assertTrue(base.endswith('_base'));self.assertEqual(store.active_version(sid),base)
            payload=dict(frame_index=0,annotations=[dict(id='raw-0',class_name='Vehicle',score=.9,center=dict(x=10,y=0,z=1),size=dict(x=4,y=2,z=1.5),yaw=0,source_model='detector')],meta={'detection_completed':True})
            source=scene.frame_file(base,0);source.write_text(json.dumps(payload));before=source.read_bytes()
            run=store.begin_tracking_run(sid,'job1',dict(method='lidar_only'))
            self.assertTrue(run.endswith('_lidar-tracking'));self.assertEqual(store.begin_tracking_run(sid,'job1',dict(method='lidar_only')),run)
            self.assertEqual(scene.read_version(run)['parent'],base)
            tracked=Box3D.model_validate(dict(payload['annotations'][0],track_id='L00001',roll=.02,pitch=.03,world_frame='map',world_center=dict(x=10,y=0,z=1)))
            store.write_tracking_frame(sid,run,0,[tracked])
            self.assertIsNone(store.get_annotations(sid,0)[0].track_id)
            store.activate_tracking_run(sid,run,dict(tracks=[]),1)
            self.assertEqual(store.get_annotations(sid,0)[0].track_id,'L00001');self.assertEqual(scene.read_scene()['active_version'],run)
            self.assertEqual(scene.read_version(run)['status'],'complete');self.assertTrue(scene.report_file(run).is_file())
            edited=store.upsert_annotation(sid,0,'raw-0',UpdateAnnotationRequest(yaw=.3),tracking_pose=np.eye(4).tolist())
            self.assertEqual(edited.source_model,'manual');self.assertTrue(edited.track_locked)
            self.assertAlmostEqual(edited.world_center.x,10)
            self.assertEqual(len(edited.world_rotation_xyzw),4)
            self.assertEqual(source.read_bytes(),before)
            self.assertIsNone(store.get_detection_source_annotations(sid,0)[0].track_id)
            reloaded=AnnotationStore(directory)
            self.assertAlmostEqual(reloaded.get_annotations(sid,0)[0].yaw,.3)
            with self.assertRaisesRegex(ValueError,'completed or different'):store.begin_tracking_run(sid,'job1',dict(method='lidar_only'))

    def test_incomplete_layer_cannot_be_activated(self):
        with tempfile.TemporaryDirectory() as directory:
            store=AnnotationStore(directory);run=store.begin_tracking_run('seq','partial',{})
            with self.assertRaisesRegex(ValueError,'incomplete'):store.activate_tracking_run('seq',run,{},2)
            self.assertIsNone(store._active_layer('seq'))

    def test_same_scene_name_of_another_sequence_is_kept_apart(self):
        with tempfile.TemporaryDirectory() as directory:
            store=AnnotationStore(directory);store.initialize_sequence(summary('aaaaaaaa-1'));store.initialize_sequence(summary('bbbbbbbb-2'))
            self.assertEqual(store.scene('aaaaaaaa-1').name,'Scene');self.assertEqual(store.scene('bbbbbbbb-2').name,'Scene__bbbbbbbb')
            self.assertEqual(AnnotationStore(directory).scene('bbbbbbbb-2').name,'Scene__bbbbbbbb')

    def test_new_detection_source_keeps_van_provenance_and_legacy(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);store=AnnotationStore(str(root));sid='seq'
            baseline=root/'scenes'/sid/'versions'/'base'/'frames';baseline.mkdir(parents=True)
            b=dict(id='old',class_name='Vehicle',score=.8,center=dict(x=10,y=0,z=1),size=dict(x=4,y=2,z=2),yaw=0,source_model='test')
            (baseline/'000000.json').write_text(json.dumps({'annotations':[b]}));before=(baseline/'000000.json').read_bytes()
            detections=root/'detection_runs/new/frames';detections.mkdir(parents=True)
            new=dict(b,id='new',class_name='van',detection={'raw_class':'truck','van_evidence':{'score':.9}})
            (detections/'000000.json').write_text(json.dumps({'annotations':[new]}))
            scene=store.scene(sid);scene.update_scene(base_version='base',active_version='base',detection_source={'path':'detection_runs/new/frames'})
            observed=store.get_detection_source_annotations(sid,0)[0]
            self.assertEqual(observed.class_name,'van');self.assertEqual(observed.detection,new['detection'])
            self.assertEqual(store.get_legacy_detection_annotations(sid,0)[0].id,'old')
            self.assertEqual((baseline/'000000.json').read_bytes(),before)
            scene.update_scene(detection_source={'path':'../outside'})
            with self.assertRaisesRegex(ValueError,'inside project'):store.get_detection_source_annotations(sid,0)


if __name__=='__main__':unittest.main()
