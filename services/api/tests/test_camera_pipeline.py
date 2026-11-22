import base64,io,json,tempfile,unittest,zlib
from pathlib import Path
import numpy as np
from PIL import Image
from app.models import Box2DAnnotation,AutoLabelRequest
from app.services.job_manager import JobManager
from app.services.annotation_store import AnnotationStore

class CameraPipelineTest(unittest.TestCase):
    def test_detection_rectangle_is_not_a_semantic_mask(self):
        manager=JobManager.__new__(JobManager)
        with tempfile.TemporaryDirectory() as d:
            image=Path(d)/'image.png';Image.new('RGB',(24,20)).save(image)
            a=Box2DAnnotation(id='x',class_name='van',bbox_2d=dict(x1=0,y1=0,x2=20,y2=18),score=.9)
            png=manager._render_yolo_semantic_mask(str(image),[a]);self.assertFalse(np.array(Image.open(io.BytesIO(png))).any())

    def test_lossless_mask_hole_and_seven_class_names_survive_api(self):
        manager=JobManager.__new__(JobManager);mask=np.zeros((20,24),bool);mask[3:17,4:21]=True;mask[6:12,7:16]=False
        encoded=dict(mask_encoding='packed_bits_zlib_base64',mask_shape=list(mask.shape),mask_data=base64.b64encode(zlib.compress(np.packbits(mask).tobytes())).decode())
        raw=[dict(id='m',class_name='van',score=.9,bbox_2d=dict(x1=0,y1=0,x2=24,y2=20),mask_polygons=[],inference=encoded)]
        normalized=manager._normalize_yolo_annotations(raw,score_threshold=.5);self.assertEqual(normalized[0].class_name,'van')
        self.assertEqual(manager._normalize_yolo_class('motorcycle'),'motorcycle')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'image.png';Image.new('RGB',(24,20)).save(p)
            output=np.array(Image.open(io.BytesIO(manager._render_yolo_semantic_mask(str(p),normalized))))
            np.testing.assert_array_equal(output.any(axis=2),mask)

    def test_yolo_completion_does_not_skip_sam_or_changed_prompts(self):
        with tempfile.TemporaryDirectory() as d:
            store=AnnotationStore(str(Path(d)/'annotations'));manager=JobManager.__new__(JobManager);manager.annotation_store=store
            y=AutoLabelRequest(sequence_id='seq',start_frame=0,end_frame=0,task_name='2D Semantic Segmentation',model_profile_id='yolo26l_2d_segmentation',score_threshold=.5)
            config=dict(score_threshold=.5,text_prompts=None,task_name=y.task_name)
            store.write_camera_inference_result('seq',0,y.model_profile_id,dict(annotations=[]),config)
            self.assertTrue(manager._has_auto_label_record(y,0))
            s=y.model_copy(update={'model_profile_id':'sam3_text_7_segmentation','text_prompts':['van']})
            self.assertFalse(manager._has_auto_label_record(s,0))
            store.write_camera_inference_result('seq',0,s.model_profile_id,dict(annotations=[]),dict(config,text_prompts=['van']))
            self.assertTrue(manager._has_auto_label_record(s,0))
            self.assertFalse(manager._has_auto_label_record(s.model_copy(update={'text_prompts':['bus']}),0))

if __name__=='__main__':unittest.main()
