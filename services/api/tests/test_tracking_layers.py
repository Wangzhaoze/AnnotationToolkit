import hashlib,json,tempfile,unittest
import numpy as np
from pathlib import Path
from app.models import Box3D,UpdateAnnotationRequest
from app.services.annotation_store import AnnotationStore


class TrackingLayerTest(unittest.TestCase):
    def test_staging_activation_and_manual_edits_preserve_raw(self):
        with tempfile.TemporaryDirectory() as directory:
            store=AnnotationStore(directory);sid='test-sequence';root=Path(directory)/sid/'frames';root.mkdir(parents=True)
            payload=dict(frame_index=0,annotations=[dict(id='raw-0',class_name='Vehicle',score=.9,center=dict(x=10,y=0,z=1),size=dict(x=4,y=2,z=1.5),yaw=0,source_model='detector')],meta={'detection_completed':True})
            source=root/'000000.json';source.write_text(json.dumps(payload));before=source.read_bytes()
            store.begin_tracking_run(sid,'run1',dict(method='lidar_only'))
            tracked=Box3D.model_validate(dict(payload['annotations'][0],track_id='L00001',roll=.02,pitch=.03,world_frame='map',world_center=dict(x=10,y=0,z=1)))
            store.write_tracking_frame(sid,'run1',0,[tracked])
            self.assertIsNone(store.get_annotations(sid,0)[0].track_id)
            store.activate_tracking_run(sid,'run1',dict(tracks=[]),1)
            self.assertEqual(store.get_annotations(sid,0)[0].track_id,'L00001')
            edited=store.upsert_annotation(sid,0,'raw-0',UpdateAnnotationRequest(yaw=.3),tracking_pose=np.eye(4).tolist())
            self.assertEqual(edited.source_model,'manual');self.assertTrue(edited.track_locked)
            self.assertAlmostEqual(edited.world_center.x,10)
            self.assertEqual(len(edited.world_rotation_xyzw),4)
            self.assertEqual(source.read_bytes(),before)
            self.assertIsNone(store.get_detection_source_annotations(sid,0)[0].track_id)
            reloaded=AnnotationStore(directory)
            self.assertAlmostEqual(reloaded.get_annotations(sid,0)[0].yaw,.3)

    def test_incomplete_layer_cannot_be_activated(self):
        with tempfile.TemporaryDirectory() as directory:
            store=AnnotationStore(directory);store.begin_tracking_run('seq','partial',{})
            with self.assertRaisesRegex(ValueError,'incomplete'):store.activate_tracking_run('seq','partial',{},2)
            self.assertIsNone(store._active_layer('seq'))

    def test_new_detection_source_keeps_van_provenance_and_legacy(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);store=AnnotationStore(str(root/'annotations'));sid='seq'
            baseline=root/'annotations'/sid/'frames';baseline.mkdir(parents=True)
            b=dict(id='old',class_name='Vehicle',score=.8,center=dict(x=10,y=0,z=1),size=dict(x=4,y=2,z=2),yaw=0,source_model='test')
            (baseline/'000000.json').write_text(json.dumps({'annotations':[b]}));before=(baseline/'000000.json').read_bytes()
            detections=root/'detection_runs/new/frames';detections.mkdir(parents=True)
            new=dict(b,id='new',class_name='van',detection={'raw_class':'truck','van_evidence':{'score':.9}})
            (detections/'000000.json').write_text(json.dumps({'annotations':[new]}))
            pointer=baseline.parent/'detection_source.json';pointer.write_text(json.dumps({'path':'detection_runs/new/frames'}))
            observed=store.get_detection_source_annotations(sid,0)[0]
            self.assertEqual(observed.class_name,'van');self.assertEqual(observed.detection,new['detection'])
            self.assertEqual(store.get_legacy_detection_annotations(sid,0)[0].id,'old')
            self.assertEqual((baseline/'000000.json').read_bytes(),before)
            pointer.write_text(json.dumps({'path':'../outside'}))
            with self.assertRaisesRegex(ValueError,'inside project'):store.get_detection_source_annotations(sid,0)


if __name__=='__main__':unittest.main()
